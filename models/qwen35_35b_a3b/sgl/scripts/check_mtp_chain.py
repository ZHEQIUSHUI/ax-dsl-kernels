"""CRUN check of the static MTP draft chain on real board inputs.

Inputs are the first mtp.t1 call captured with GGML_AXERA_DUMP_ROLE=mtp.t1.
The embedding table, draft head weights and MTP weights are the board model's
real tensors.  Reference is STEPS sequential torch MTP blocks plus the draft
head argmax, with the same table gathers.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axnn.dsl as ax  # noqa: E402
from gguf import GGUFReader, dequantize  # noqa: E402
from mtp_pack import pack_tensors  # noqa: E402
from mtp_ref35 import mtp_rows, deq_mx4  # noqa: E402
from sgl_kernel_axera.models.qwen36_35b_a3b.mtp_chain import prepare_mtp_chain  # noqa: E402
from sgl_kernel_axera.models.qwen36_35b_a3b.mtp import prepare_mtp  # noqa: E402

H = 2048
OUT = Path(os.environ.get("OUT", "/data/junda/work/qsmall/mtp35f/kbuild_chain"))
REAL = Path(os.environ.get("REAL", str(OUT / "real")))
GGUF = os.environ.get("GGUF", "/data/junda/work/qsmall/sgl35/mxfp4_moe.gguf")
DRAFT_IDS = Path(os.environ.get("DRAFT_IDS", "/data/junda/work/qsmall/mtp35f/pkg/fp8_kernels/draft_vocab.i32"))
HEAD_W = Path(os.environ.get("HEAD_W", "/data/junda/work/qsmall/mtp35e/kbuild/axrun/w.bin"))
HEAD_S = Path(os.environ.get("HEAD_S", "/data/junda/work/qsmall/mtp35e/kbuild/axrun/s.bin"))
TIE_MARGIN = float(os.environ.get("TIE_MARGIN", "1e-4"))
STEPS = int(os.environ.get("STEPS", "3"))
assert 2 <= STEPS <= 3, STEPS


def cos(a, b):
    a = torch.as_tensor(a).float().reshape(-1)
    b = torch.as_tensor(b).float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


def read_i32(name):
    return torch.from_numpy(np.fromfile(REAL / f"{name}.bin", dtype=np.int32).copy())


def load_bf16(name):
    raw = np.fromfile(REAL / f"{name}.bin", dtype=np.uint16).copy()
    return torch.from_numpy(raw).view(torch.bfloat16).reshape(-1, H)


def load_embedding():
    cache = OUT / "emb_table_bf16.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu")
    t0 = time.time()
    reader = GGUFReader(GGUF)
    t = next(t for t in reader.tensors if t.name == "token_embd.weight")
    rows = []
    for start in range(0, t.data.shape[0], 16384):
        d = dequantize(t.data[start:start + 16384], t.tensor_type)
        rows.append(torch.from_numpy(d).to(torch.bfloat16))
    table = torch.cat(rows, 0).contiguous()
    torch.save(table, cache)
    print(f"embedding table {tuple(table.shape)} in {time.time() - t0:.1f}s", flush=True)
    return table


def load_head():
    q = torch.from_numpy(np.fromfile(HEAD_W, dtype=np.uint8).copy()).view(torch.float4_e2m1fn_x2).reshape(65536, H // 2)
    s = torch.from_numpy(np.fromfile(HEAD_S, dtype=np.uint8).copy()).view(torch.float8_e8m0fnu).reshape(65536, H // 32)
    ids = torch.from_numpy(np.fromfile(DRAFT_IDS, dtype=np.int32).copy())
    return q, s, ids


def main():
    table = load_embedding()
    e0 = load_bf16("e")[0]
    hit = torch.nonzero(torch.eq(table, e0).all(dim=-1), as_tuple=False).flatten()
    assert hit.numel() >= 1, "the captured embedding row is not in the token table"
    token0 = int(hit[0])
    print(f"captured token id {token0} ({'unique' if hit.numel() == 1 else 'duplicate row'})", flush=True)

    h0 = load_bf16("h")
    pos0 = int(read_i32("positions")[0])
    pos = torch.arange(pos0, pos0 + 3, dtype=torch.int32)
    pids = torch.stack([pos] * 3)
    cells = pos.long()
    indptr = torch.stack([torch.tensor([0, int(c) // 256 + 1], dtype=torch.int32) for c in cells])
    loc = torch.stack([torch.div(pos, 256, rounding_mode="floor"), pos % 256], dim=-1).to(torch.int32)
    ntok = torch.ones(3, dtype=torch.int32)
    indices = read_i32("indices")
    kv_board = torch.from_numpy(np.fromfile(REAL / "paged_kv.bin", dtype=np.uint16).copy()).view(torch.bfloat16)
    kv_board = kv_board.reshape(1024, 2, 256, 2, 256)

    w = pack_tensors()
    hw, hs, dids = load_head()
    weights = dict(w)
    weights.update(emb_weight=table, draft_ids=dids, dhw=hw, dhs=hs)

    cache = OUT / "cache_chain"
    files = glob.glob(str(cache / "**" / "*.compiled.axmodel"), recursive=True)
    assert files, f"no compiled artifact under {cache}"
    files = [max(files, key=os.path.getmtime)]
    key = Path(files[0]).name.split(".")[1]
    ax.init(chip_num=1, core_num=4)
    kernel, args = prepare_mtp_chain(weights, cache_path=cache, run_mode="CRUN")
    kernel.gen_cache_key = lambda: key

    in_ids = torch.tensor([token0], dtype=torch.int32)
    out_e = [torch.zeros(1, 1, H, dtype=torch.bfloat16) for _ in range(3)]
    out_ids = torch.zeros(3, dtype=torch.int32)
    out_hnext = [torch.zeros(1, 1, H, dtype=torch.bfloat16) for _ in range(3)]
    kv_kernel = kv_board.clone()
    t0 = time.time()
    kernel[4](in_ids, h0.reshape(1, 1, H), pos, pids, indptr, loc, ntok, indices, kv_kernel,
              e0=out_e[0], e1=out_e[1], e2=out_e[2], out_ids=out_ids,
              out_hnext0=out_hnext[0], out_hnext1=out_hnext[1], out_hnext2=out_hnext[2], **args)
    print(f"chain kernel {time.time() - t0:.1f}s", flush=True)

    kv_ref = kv_board.clone()
    head = deq_mx4(hw, hs)
    e = table[token0:token0 + 1]
    h = h0
    ref_ids, ref_hn, ref_hr, margins = [], [], [], []
    for r in range(STEPS):
        diag = {}
        hn, hr = mtp_rows(e, h, cells[r:r + 1], kv_ref, w, ntok=1, diag=diag)
        logits = hn.float() @ head.T
        local = int(torch.argmax(logits, dim=-1)[0])
        gid = int(dids[local])
        ref_ids.append(gid)
        ref_hn.append(hn[0].clone())
        ref_hr.append(hr[0].clone())
        margins.append(float(diag.get("margin", [1.0])[0]))
        e = table[gid:gid + 1]
        h = hn

    ref_ids_t = torch.tensor(ref_ids, dtype=torch.int32)
    ref_hn = torch.stack(ref_hn)
    ref_hr = torch.stack(ref_hr)
    kv_actual = kv_kernel[cells // 256, :, cells % 256][:STEPS]
    kv_ref_rows = kv_ref[cells // 256, :, cells % 256][:STEPS]
    res = {
        "ids_exact": int(torch.equal(out_ids[:STEPS], ref_ids_t)),
        "hnext_rows": min(cos(out_hnext[r][0, 0], ref_hn[r]) for r in range(STEPS)),
        "kvk": cos(kv_actual[:, 0], kv_ref_rows[:, 0]),
        "kvv": cos(kv_actual[:, 1], kv_ref_rows[:, 1]),
    }
    print("ids kernel", out_ids[:STEPS].tolist(), "ref", ref_ids, flush=True)
    ein = [token0] + ref_ids
    for r in range(STEPS):
        print(f"e{r} exact", int(torch.equal(out_e[r][0, 0], table[ein[r]])),
              f"cos {cos(out_e[r][0, 0], table[ein[r]]):.8f}", flush=True)
    print("row cos", " ".join(f"hnext{r} {cos(out_hnext[r][0, 0], ref_hn[r]):.8f}"
                              for r in range(STEPS)), flush=True)
    print("row0 shard cos", " ".join(f"{i}:{cos(out_hnext[0][0, 0, i*512:(i+1)*512], ref_hn[0, i*512:(i+1)*512]):.6f}"
                                     for i in range(4)), flush=True)
    print("kv row cos", " ".join(f"k{r} {cos(kv_actual[r, 0], kv_ref_rows[r, 0]):.8f} v{r} {cos(kv_actual[r, 1], kv_ref_rows[r, 1]):.8f}"
                                 for r in range(STEPS)), flush=True)
    kv_chain = kv_board.clone()
    kv_chain[cells[0] // 256, :, cells[0] % 256] = kv_actual[0]
    hn1_chain, _ = mtp_rows(table[ref_ids[0]:ref_ids[0] + 1], out_hnext[0][0, 0].reshape(1, H).float().bfloat16(),
                            cells[1:2], kv_chain, w, ntok=1)
    print(f"hnext1 vs reference-from-kernel-h0 {cos(out_hnext[1][0, 0], hn1_chain[0]):.8f}", flush=True)

    t1_cache = OUT / "cache_t1"
    t1, t1w = prepare_mtp(w, cache_path=t1_cache, run_mode="CRUN")
    t1_files = glob.glob(str(t1_cache / "**" / "*.compiled.axmodel"), recursive=True)
    if t1_files:
        t1.gen_cache_key = lambda: Path(max(t1_files, key=os.path.getmtime)).name.split(".")[1]
    h_seq = h0.reshape(1, 1, H).contiguous()
    kv_seq = kv_board.clone()
    seq_h = []
    tok = token0
    for r in range(STEPS):
        hn_s = torch.zeros(1, 1, H, dtype=torch.bfloat16)
        hr_s = torch.zeros(1, 1, H, dtype=torch.bfloat16)
        t1[4, 4](table[tok:tok + 1].reshape(1, 1, H), h_seq, pids[:, r:r + 1].contiguous(),
                 pos[r:r + 1].contiguous(), indptr[r].contiguous(), indices, loc[r:r + 1].contiguous(),
                 ntok[r:r + 1].contiguous(), kv_seq, hn_s, hr_s, **t1w)
        seq_h.append(hn_s[0, 0].clone())
        h_seq = hn_s
        tok = ref_ids[r]
    seq_cos = [cos(out_hnext[r][0, 0], seq_h[r]) for r in range(STEPS)]
    print("chain vs sequential t1 " + " ".join(
        f"h{r} {seq_cos[r]:.8f}" for r in range(STEPS)), flush=True)
    print(" ".join(f"{k} {v if k == 'ids_exact' else format(v, '.8f')}" for k, v in res.items()), flush=True)
    print("router margins", " ".join(f"{m:.3g}" for m in margins), flush=True)
    seq_worst = min(seq_cos)
    ok = res["ids_exact"] and min(seq_worst, res["kvk"], res["kvv"]) >= 0.9999
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
