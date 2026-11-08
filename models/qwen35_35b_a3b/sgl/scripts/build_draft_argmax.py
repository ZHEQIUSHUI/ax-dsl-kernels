"""Build the draft head's MXFP4 projection + greedy argmax on CRUN.

The draft head consumes the MTP block's already-normalized shared-head row and
projects it onto the draft vocabulary (C = 65536 of the model's 248320 ids,
ascending).  The previous kernel wrote all C logits (256 KiB) and the host ran a
top-K over them.  This one returns only the winning local id and its logit, so
the host neither reads the row nor scans it.

The vocabulary is split over four cores; each core reduces its CHUNKS blocks to
one (max, index), and core 0 reduces the four.  AxArgMax's first-index tie rule
and increasing block/core order make an exact tie resolve to the lowest local
id, which is the lowest global id (the draft vocab is ascending) - the same row
llama.cpp's greedy sampler picks from the full logits.

    RUN_MODE=CRUN python scripts/build_draft_argmax.py <out_dir>
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl import builder_ as B
from axnn.dsl.kernels.utils.linear import linear

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board_io  # noqa: E402

C = int(os.environ.get("DRAFT_C", "65536"))
K = int(os.environ.get("DRAFT_K", "2048"))
CORES = int(os.environ.get("CORES", "4"))
CHUNKS = int(os.environ.get("CHUNKS", "8"))
TILE = int(os.environ.get("DRAFT_TILE", "0")) or max(16, min(1024, (256 * 1024) // (K // 2)))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out_draft_argmax")


class Compiled(Exception):
    pass


def draft_head_argmax(x, w, s, ids, top_logits):
    core = ax.program_id(0)
    per_core = C // CORES
    chunk_rows = per_core // CHUNKS
    rows0 = core * per_core

    xh = ax.dsl.load(x)
    chunk_max = ax.dsl.create_tensor((1, CHUNKS), ax.fp32, ax.MemoryType.OCM, name="draft_argmax_chunk_max")
    chunk_id = ax.dsl.create_tensor((1, CHUNKS), ax.int32, ax.MemoryType.OCM, name="draft_argmax_chunk_id")
    for c in range(CHUNKS):
        rows = slice(rows0 + c * chunk_rows, rows0 + (c + 1) * chunk_rows)
        raw = ax.dsl.create_tensor((1, chunk_rows), ax.fp32, ax.MemoryType.OCM, name=f"draft_argmax_raw_{c}")
        linear(xh, w[rows], s[rows], f"draft_argmax_{c}", output_dtype=ax.fp32, oc_tile_size=TILE, r=raw)
        ax.dsl.max(raw, dim=-1, keepdim=True, r=chunk_max[:, c:c + 1])
        ax.dsl.argmax(raw, dim=-1, keepdim=True, r=chunk_id[:, c:c + 1])

    local_pos = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM, name="draft_argmax_local_pos")
    local_v = ax.dsl.create_tensor((1, 1), ax.fp32, ax.MemoryType.OCM, name="draft_argmax_local_value")
    local_i = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM, name="draft_argmax_local_id")
    ax.dsl.max(chunk_max, dim=-1, keepdim=True, r=local_v)
    ax.dsl.argmax(chunk_max, dim=-1, keepdim=True, r=local_pos)
    ax.dsl.gather(chunk_id, local_pos, dim=-1, r=local_i)
    # the chunk's first token: the per-chunk argmax is relative to its chunk, the core's to its range
    chunk_step = ax.dsl.full((1, 1), ax.int32, fill_value=chunk_rows)
    chunk_off = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM, name="draft_argmax_chunk_offset")
    ax.dsl.mul(local_pos, chunk_step, r=chunk_off)
    ax.dsl.add(local_i, chunk_off, r=local_i)
    off = ax.dsl.full((1, 1), ax.int32, fill_value=rows0)
    ax.dsl.add(local_i, off, r=local_i)

    cross_v = ax.dsl.create_tensor((1, CORES), ax.fp32, ax.MemoryType.SHARED_OCM, name="draft_argmax_cross_values")
    cross_i = ax.dsl.create_tensor((1, CORES), ax.int32, ax.MemoryType.SHARED_OCM, name="draft_argmax_cross_ids")
    ax.dsl.move(local_v, r=cross_v[:, core:core + 1])
    ax.dsl.move(local_i, r=cross_i[:, core:core + 1])
    axd.pub(cross_v)
    axd.pub(cross_i)
    axd.sub(cross_v)
    axd.sub(cross_i)

    if core == 0:
        final_pos = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM, name="draft_argmax_final_pos")
        final_i = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM, name="draft_argmax_final_id")
        final_v = ax.dsl.create_tensor((1, 1), ax.fp32, ax.MemoryType.OCM, name="draft_argmax_final_value")
        ax.dsl.argmax(cross_v, dim=-1, keepdim=True, r=final_pos)
        ax.dsl.gather(cross_i, final_pos, dim=-1, r=final_i)
        ax.dsl.max(cross_v, dim=-1, keepdim=True, r=final_v)
        ax.dsl.store(final_i.reshape(1), r=ids)
        ax.dsl.store(final_v.reshape(1), r=top_logits)
    return ids, top_logits


def main():
    # The compile writes the artifact; the CRUN simulation after it is wasted work
    # (and a multi-GB trace) for a build that only needs the .axmodel.
    for _cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
        setattr(_cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))
    assert C % (CORES * CHUNKS) == 0 and K % 32 == 0
    OUT.mkdir(parents=True, exist_ok=True)
    BUILD = OUT / "build"
    BUILD.mkdir(parents=True, exist_ok=True)
    os.chdir(BUILD)
    ax.init(chip_num=1, core_num=CORES)
    w = torch.zeros((C, K // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.zeros((C, K // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    x = torch.zeros((1, K), dtype=torch.bfloat16)
    ids = torch.zeros((1,), dtype=torch.int32)
    logits = torch.zeros((1,), dtype=torch.float32)
    k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=BUILD, dump_path=BUILD / "artifacts")(
        draft_head_argmax)
    try:
        k[CORES](x, w, s, ids, logits)
    except Compiled:
        pass
    files = glob.glob(str(BUILD / "**" / "*.compiled.axmodel"), recursive=True)
    assert len(files) == 1, files
    dst = board_io.kernel_file(str(OUT), f"qwen35_lm_head_draft_argmax_n{C}_k{K}", CORES)
    shutil.copy(files[0], dst)
    print("fixed:", board_io.fix(dst), flush=True)
    print("wrote", dst, os.path.getsize(dst), flush=True)


if __name__ == "__main__":
    main()
