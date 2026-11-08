"""One-call static Qwen3.5-35B-A3B MTP draft chain.

The chain runs three MTP blocks back to back.  Each block writes its KV page
rows, produces hnext/hraw, the draft head picks one token id, and a gather from
the token embedding table supplies the next block's e.  Nothing loops at
runtime: the graph contains three concrete MTP blocks, three head reductions
and two embedding gathers.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils.linear import linear
from sgl_kernel_axera.models.qwen36_35b_a3b.mtp import mtp_block

C = 65536
K = 2048
CORES = 4
CHUNKS = 8
TILE = max(16, min(1024, (256 * 1024) // (K // 2)))
STEPS = int(os.environ.get("STEPS", "3"))
assert 2 <= STEPS <= 3, STEPS


def _ddr(name, shape, dtype):
    return ax.dsl.create_tensor(shape, dtype, ax.MemoryType.DDR, name=name)


def _gather_embedding(token_id, table, out, core, hidden):
    width = hidden // CORES
    start = core * width
    end = start + width
    shard = ax.dsl.create_tensor((1, width), table.dtype, ax.MemoryType.OCM,
                                 name=f"mtp_chain_emb_shard_{core}")
    ax.dsl.index_select(table[:, start:end], token_id.reshape(1), dim=0, r=shard)
    ax.dsl.store(shard.reshape(1, 1, width), r=out[:, :, start:end])


def _draft_id(x, w, s, draft_ids, core):
    per_core = C // CORES
    chunk_rows = per_core // CHUNKS
    rows0 = core * per_core

    xh = ax.dsl.load(x)
    chunk_max = ax.dsl.create_tensor((1, CHUNKS), ax.fp32, ax.MemoryType.OCM,
                                     name=f"mtp_chain_head_max_{core}")
    chunk_id = ax.dsl.create_tensor((1, CHUNKS), ax.int32, ax.MemoryType.OCM,
                                    name=f"mtp_chain_head_id_{core}")
    for c in range(CHUNKS):
        rows = slice(rows0 + c * chunk_rows, rows0 + (c + 1) * chunk_rows)
        raw = ax.dsl.create_tensor((1, chunk_rows), ax.fp32, ax.MemoryType.OCM,
                                   name=f"mtp_chain_head_raw_{core}_{c}")
        linear(xh, w[rows], s[rows], f"mtp_chain_head_{core}_{c}", output_dtype=ax.fp32,
               oc_tile_size=TILE, r=raw)
        ax.dsl.max(raw, dim=-1, keepdim=True, r=chunk_max[:, c:c + 1])
        ax.dsl.argmax(raw, dim=-1, keepdim=True, r=chunk_id[:, c:c + 1])

    local_pos = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM,
                                     name=f"mtp_chain_head_pos_{core}")
    local_v = ax.dsl.create_tensor((1, 1), ax.fp32, ax.MemoryType.OCM,
                                   name=f"mtp_chain_head_value_{core}")
    local_i = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM,
                                   name=f"mtp_chain_head_local_{core}")
    ax.dsl.max(chunk_max, dim=-1, keepdim=True, r=local_v)
    ax.dsl.argmax(chunk_max, dim=-1, keepdim=True, r=local_pos)
    ax.dsl.gather(chunk_id, local_pos, dim=-1, r=local_i)
    chunk_step = ax.dsl.full((1, 1), ax.int32, fill_value=chunk_rows)
    chunk_off = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM,
                                     name=f"mtp_chain_head_chunk_off_{core}")
    ax.dsl.mul(local_pos, chunk_step, r=chunk_off)
    ax.dsl.add(local_i, chunk_off, r=local_i)
    off = ax.dsl.full((1, 1), ax.int32, fill_value=rows0)
    ax.dsl.add(local_i, off, r=local_i)

    cross_v = ax.dsl.create_tensor((1, CORES), ax.fp32, ax.MemoryType.SHARED_OCM,
                                   name=f"mtp_chain_head_values_{core}")
    cross_i = ax.dsl.create_tensor((1, CORES), ax.int32, ax.MemoryType.SHARED_OCM,
                                   name=f"mtp_chain_head_ids_{core}")
    ax.dsl.move(local_v, r=cross_v[:, core:core + 1])
    ax.dsl.move(local_i, r=cross_i[:, core:core + 1])
    axd.pub(cross_v)
    axd.pub(cross_i)
    axd.sub(cross_v)
    axd.sub(cross_i)

    # Every core repeats the four-way reduction so the final id needs no second
    # broadcast before the embedding gather.
    final_pos = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM,
                                     name=f"mtp_chain_head_final_pos_{core}")
    final_i = ax.dsl.create_tensor((1, 1), ax.int32, ax.MemoryType.OCM,
                                   name=f"mtp_chain_head_final_id_{core}")
    ax.dsl.argmax(cross_v, dim=-1, keepdim=True, r=final_pos)
    ax.dsl.gather(cross_i, final_pos, dim=-1, r=final_i)
    return ax.dsl.index_select(draft_ids, final_i, dim=0)


def mtp_chain(
    token_id,
    h0,
    positions,
    position_ids,
    indptr,
    cache_location,
    ntok,
    indices,
    paged_kv,
    emb_weight,
    draft_ids,
    dhw,
    dhs,
    e0,
    e1,
    e2,
    out_ids,
    out_hnext0,
    out_hnext1,
    out_hnext2,
    mrope_section,
    **w,
):
    core = ax.program_id(0)
    hidden = h0.shape[-1]
    width = hidden // CORES
    owned = slice(core * width, (core + 1) * width)

    id_cur = ax.dsl.load(token_id)
    pids_all = ax.dsl.load(position_ids)
    h_cur = h0
    es = (e0, e1, e2)
    out_hnext = (out_hnext0, out_hnext1, out_hnext2)
    for r in range(STEPS):
        e = es[r]
        _gather_embedding(id_cur, emb_weight, e, core, hidden)
        axd.pub(e)
        axd.sub(e)

        hn = out_hnext[r]
        hr = _ddr(f"mtp_chain_hraw_{r}", (1, 1, hidden), h0.dtype)
        mtp_block(
            e,
            h_cur,
            pids_all[:, r:r + 1],
            positions[r:r + 1],
            indptr[r:r + 1].reshape(2),
            indices,
            cache_location[r:r + 1, :],
            ntok[r:r + 1],
            paged_kv,
            hn,
            hr,
            mrope_section,
            **w,
        )
        axd.pub(hn)
        axd.sub(hn)
        id_cur = _draft_id(hn.reshape(1, hidden), dhw, dhs, draft_ids, core)

        if core == 0:
            ax.dsl.store(id_cur.reshape(1), r=out_ids[r:r + 1])
        h_cur = hn

    # Keep the IO signature stable for the adapter: a two-step chain still exposes the third slot,
    # but fills it with the last real step instead of running another MTP block.
    for r in range(STEPS, len(es)):
        ax.dsl.store(ax.dsl.load(es[r - 1]), r=es[r])
        ax.dsl.store(ax.dsl.load(out_hnext[r - 1]), r=out_hnext[r])
    return e0, e1, e2, out_ids, out_hnext0, out_hnext1, out_hnext2


@torch.no_grad()
def prepare_mtp_chain(weights, *, cache_path, run_mode=None):
    cache_path = Path(cache_path)
    kernel = ax.builder(
        run_mode=ax.RunMode(run_mode or os.getenv("RUN_MODE", "CRUN")),
        const_inputs=["mrope_section"],
        enable_cache=True,
        unique_axmodel=True,
        cache_path=cache_path,
        dump_path=cache_path / "artifacts",
    )(mtp_chain)
    return kernel, dict(mrope_section=(11, 11, 10), **weights)
