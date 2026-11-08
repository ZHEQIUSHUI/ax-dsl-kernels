"""Write the static MTP chain's real board inputs for standalone axrun."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import torch

from mtp_pack import pack_tensors, rope_cache

H = 2048
OUT = Path(os.environ.get("OUT", "/data/junda/work/qsmall/mtp35f/kbuild_chain2/axrun"))
REAL = Path(os.environ.get("REAL", "/data/junda/work/qsmall/mtp35f/kbuild_chain/real"))
EMB = Path(os.environ.get("EMB", "/data/junda/work/qsmall/mtp35f/kbuild_chain2/emb_table_bf16.pt"))
HEAD_W = Path(os.environ.get("HEAD_W", "/data/junda/work/qsmall/mtp35e/kbuild/axrun/w.bin"))
HEAD_S = Path(os.environ.get("HEAD_S", "/data/junda/work/qsmall/mtp35e/kbuild/axrun/s.bin"))
DRAFT_IDS = Path(os.environ.get("DRAFT_IDS", "/data/junda/work/qsmall/mtp35f/pkg/fp8_kernels/draft_vocab.i32"))
PAGES = int(os.environ.get("MTP_PAGES", "1024"))


def write_i32(name, x):
    np.asarray(x, dtype=np.int32).tofile(OUT / f"{name}.bin")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = torch.load(EMB, map_location="cpu")
    e0 = torch.from_numpy(np.fromfile(REAL / "e.bin", dtype=np.uint16).copy()).view(torch.bfloat16)[:H]
    hit = torch.nonzero(torch.eq(table, e0).all(dim=-1), as_tuple=False).flatten()
    assert hit.numel() >= 1, "captured embedding row is not in token_embd"
    token0 = int(hit[0])
    pos0 = int(np.fromfile(REAL / "positions.bin", dtype=np.int32)[0])
    pos = np.arange(pos0, pos0 + 3, dtype=np.int32)
    cells = pos.astype(np.int64)

    write_i32("token_id", [token0])
    shutil.copyfile(REAL / "h.bin", OUT / "h0.bin")
    write_i32("positions", pos)
    write_i32("position_ids", np.repeat(pos[None, :], 3, axis=0))
    write_i32("indptr", np.stack([np.zeros(3, dtype=np.int32), (cells // 256 + 1).astype(np.int32)], axis=-1))
    write_i32("cache_location", np.stack([(cells // 256).astype(np.int32), (cells % 256).astype(np.int32)], axis=-1))
    write_i32("ntok", np.ones(3, dtype=np.int32))
    shutil.copyfile(REAL / "indices.bin", OUT / "indices.bin")
    shutil.copyfile(REAL / "paged_kv.bin", OUT / "paged_kv.bin")
    table.view(torch.uint8).reshape(-1).numpy().tofile(OUT / "emb_weight.bin")
    shutil.copyfile(DRAFT_IDS, OUT / "draft_ids.bin")
    shutil.copyfile(HEAD_W, OUT / "dhw.bin")
    shutil.copyfile(HEAD_S, OUT / "dhs.bin")

    tensors = pack_tensors()
    # The chain kernel's cos/sin cache is indexed by the full KV-page range
    # (PAGES * 256 rows), not pack_tensors' default 16K context; a short file
    # makes axrun fail the IO size check.
    tensors["w_attn_cos_sin_cache"] = torch.from_numpy(rope_cache(PAGES * 256))
    for name, value in tensors.items():
        if not torch.is_tensor(value):
            continue
        raw = value.contiguous().view(torch.uint8).reshape(-1)
        raw.numpy().tofile(OUT / f"{name}.bin")
    print(f"token0={token0} pos={pos.tolist()} wrote {OUT}", flush=True)
    print(f"bytes={sum(p.stat().st_size for p in OUT.glob('*.bin'))}", flush=True)


if __name__ == "__main__":
    main()
