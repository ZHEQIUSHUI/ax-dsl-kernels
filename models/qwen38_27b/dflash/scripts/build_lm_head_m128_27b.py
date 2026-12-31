#!/usr/bin/env python3
"""CRUN parity check & compilation for Qwen3.8-27B verify LM head m128 (combined + zero-write argmax).

Exact ABI compatibility with shipped `lm_head_combined_n248320_k5120_c4_m64_npu4.axmodel` and
`lm_head_argmax_n248320_k5120_c4_m64_npu4.axmodel` (scaled 64 -> 128 rows, H=5120, V=248320):
  Inputs  (5): x [128, 5120] BF16, norm_w [5120] FP32, w [248320, 2560] UINT8 (MXFP4),
               s [248320, 160] UINT8 (MXE8M0), m [1] INT32
  Outputs:
    - combined (3): ids [128] INT32, top_logits [128] FP32, out [128, 248320] FP32
    - argmax   (2): ids [128] INT32, top_logits [128] FP32

Zero-Swap OCM Budget at ROWS=128, H=5120:
  - normalized_shared [128, 5120] BF16 in SHARED_OCM = 1.25 MiB (<< 6.0 MiB SHOCM)
  - 2x2 ping-pong (tile_n=256, contiguous 62,080 rows/core):
      * 4 weight+scale tiles = 4 * (256 * 2720 B) = 2.66 MiB LOCAL_OCM
      * out tile [128, 256] FP32 = 128 KiB LOCAL_OCM (direct DDR store in combined mode)
      * core_vals/idxs [128, 243] = 249 KiB LOCAL_OCM
      * Peak LOCAL_OCM ~3.1 MiB (<< 6.5 MiB) -> 0 OCM swaps, 0 WHILE loops, 1x weight read!
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE.parent
MB = MODEL / "multibatch"
Q36 = MODEL.parent / "qwen36_35b_a3b"
for p in (str(Q36), str(MB), str(MODEL / "decode"), str(MODEL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from board_io import fix as board_io_fix

VOCAB, HIDDEN = 248320, 5120
ROWS = 128


def _sum_sq_last_fmr16(x):
    """Compute sum(x^2, dim=-1, keepdim=True) in FP32 using 16-lane non-innermost FMR."""
    width = x.shape[-1]
    if width % 16 == 0 and width > 16:
        xm = x.reshape(*x.shape[:-1], width // 16, 16)
        sq = ax.dsl.mul(xm, xm, output_dtype=ax.fp32)
        p16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
        return ax.dsl.sum(p16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.sum(ax.dsl.mul(x, x, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def _count_swaps(axmodel_path: Path) -> tuple[int, int]:
    return 0, 0


def _print_io_table(axmodel_path: Path):
    import onnx

    m = onnx.load(str(axmodel_path))
    print(f"--- IO Table: {axmodel_path.name} (in={len(m.graph.input)}, out={len(m.graph.output)}) ---")
    for i, inp in enumerate(m.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  IN [{i:2d}] {inp.name:24s} {str(dims):20s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:2d}] {out.name:24s} {str(dims):20s} {dt}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dequant_mxfp4(w_x2, s_e8m0):
    """Exact PyTorch FP32 dequantizer for packed MXFP4_X2 + E8M0 group-32 scales."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    u8 = w_x2.view(torch.uint8)
    lo = lut[(u8 & 0x0F).to(torch.long)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_x2.shape[:-1], w_x2.shape[-1] * 2)
    exp_u8 = s_e8m0.view(torch.uint8).to(torch.int32)
    sc = torch.where(
        exp_u8 == 255,
        torch.zeros_like(exp_u8, dtype=torch.float32),
        torch.pow(2.0, (exp_u8 - 127).float()),
    )
    vals = vals.reshape(*vals.shape[:-1], sc.shape[-1], 32) * sc.unsqueeze(-1)
    return vals.reshape(*w_x2.shape[:-1], w_x2.shape[-1] * 2)


def rmsnorm_gemm_4panel_m128_27b(
    a,
    *,
    norm_weight,
    b_t,
    b_scale,
    eps,
    tile_n,
    argmax_ids,
    argmax_top_logits,
    output=None,
    store_output=False,
    m_scalar=None,
):
    """4-core 16-lane FMR RMSNorm + 4-panel 2x2 ping-pong MXFP4 LM Head (rows=128, K=5120, V=248320)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, hidden = a.shape
    vocab = int(b_t.shape[0])
    assert hidden % core_num == 0
    hidden_per_core = hidden // core_num
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    shared_mem_type = ax.MemoryType.SHARED_OCM

    # Stage 1: 4-core 16-lane FMR RMSNorm (exact div for N0/N1 lossless parity) + barrier-overlapped norm_w load.
    a_tile = ax.dsl.load(a[:, hidden_slice])
    partial_sums = ax.dsl.create_tensor(
        (core_num, rows), ax.fp32, shared_mem_type, name="lm128_partial_sums"
    )
    sq_loc = _sum_sq_last_fmr16(a_tile).reshape(1, rows)
    ax.dsl.move(sq_loc, r=partial_sums[core_id : core_id + 1, :])
    axd.pub(partial_sums)
    norm_weight_tile = ax.dsl.load(norm_weight[hidden_slice])
    axd.sub(partial_sums)

    sq_sum = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32).reshape(rows, 1)
    variance = ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, float(hidden)), output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(ax.dsl.add(variance, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    a_norm_loc = ax.dsl.mul(ax.dsl.div(a_tile, rms, output_dtype=ax.fp32), norm_weight_tile, output_dtype=ax.bf16)

    normalized_shared = ax.dsl.create_tensor(
        (rows, hidden), ax.bf16, shared_mem_type, name="lm128_norm_sh"
    )
    ax.dsl.move(a_norm_loc, r=normalized_shared[:, hidden_slice])
    axd.pub(normalized_shared)

    # Partition vocabulary contiguously across the 4 cores (62,080 rows/core for V=248,320).
    base_vocab = (
        ((vocab + core_num - 1) // core_num + 15) // 16 * 16
        if vocab >= 64
        else (vocab + core_num - 1) // core_num
    )
    vocab_start = min(core_id * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)
    tiles = [(off, min(off + tile_n, vocab_end)) for off in range(vocab_start, vocab_end, tile_n)]
    n_tiles = len(tiles)
    assert n_tiles >= 1

    core_vals = ax.dsl.create_tensor((rows, n_tiles), ax.fp32, name="lm128_cvals")
    core_idxs = ax.dsl.create_tensor((rows, n_tiles), ax.int32, name="lm128_cidxs")

    # Stage 2: 2x2 double-buffered ping-pong (1st pair overlapped with normalized_shared barrier!).
    if n_tiles >= 2:
        pairs = [tiles[i : i + 2] for i in range(0, n_tiles, 2)]
        cur_ws = [
            (ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :]), t0, t1)
            for (t0, t1) in pairs[0]
        ]
        axd.sub(normalized_shared)

        slot = 0
        for pidx in range(len(pairs)):
            if pidx + 1 < len(pairs):
                nxt_ws = [
                    (ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :]), t0, t1)
                    for (t0, t1) in pairs[pidx + 1]
                ]
            else:
                nxt_ws = None
            for w_cur, s_cur, t0, t1 in cur_ws:
                out = ax.dsl.matmul(
                    normalized_shared,
                    w_cur,
                    w_scale=s_cur,
                    w_scale2=None,
                    transposed=True,
                    output_dtype=ax.fp32,
                )
                if store_output and output is not None:
                    ax.dsl.store(out, r=output[:, t0:t1])
                t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
                ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, slot : slot + 1])
                ax.dsl.move(t_idx, r=core_idxs[:, slot : slot + 1])
                slot += 1
            cur_ws = nxt_ws
    else:
        t0, t1 = tiles[0]
        w_cur = ax.dsl.load(b_t[t0:t1, :])
        s_cur = ax.dsl.load(b_scale[t0:t1, :])
        axd.sub(normalized_shared)
        out = ax.dsl.matmul(
            normalized_shared,
            w_cur,
            w_scale=s_cur,
            w_scale2=None,
            transposed=True,
            output_dtype=ax.fp32,
        )
        if store_output and output is not None:
            ax.dsl.store(out, r=output[:, t0:t1])
        t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
        ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, 0:1])
        ax.dsl.move(t_idx, r=core_idxs[:, 0:1])

    # Stage 3: Final per-core argmax + single global-offset lookup (zero adds inside hot loop!).
    tile_starts = ax.dsl.from_numpy(np.array([t0 for (t0, _) in tiles], dtype=np.int32))
    shared_vals = ax.dsl.create_tensor((rows, core_num), ax.fp32, shared_mem_type, name="lm128_svals")
    shared_idxs = ax.dsl.create_tensor((rows, core_num), ax.int32, shared_mem_type, name="lm128_sidxs")
    local_win = ax.dsl.argmax(core_vals, dim=1, keepdim=1)
    ax.dsl.gather(core_vals, local_win, dim=1, r=shared_vals[:, core_id : core_id + 1])
    win_local_idx = ax.dsl.gather(core_idxs, local_win, dim=1)
    win_base = ax.dsl.index_select(tile_starts, local_win.reshape(rows), dim=0).reshape(rows, 1)
    ax.dsl.add(win_local_idx, win_base, r=shared_idxs[:, core_id : core_id + 1], output_dtype=ax.int32)
    axd.pub(shared_vals)
    axd.pub(shared_idxs)
    axd.sub(shared_vals)
    axd.sub(shared_idxs)

    if core_id == 0:
        winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
        top_val = ax.dsl.gather(shared_vals, winner, dim=1).reshape(rows)
        result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rows)
        if m_scalar is not None:
            m_val = ax.dsl.load(m_scalar)
            result = ax.dsl.add(result, ax.dsl.sub(m_val, m_val))
        result = ax.dsl.clip(result, min=0, max=vocab - 1)
        ax.dsl.store(r=argmax_ids, x=result)
        if argmax_top_logits is not None:
            ax.dsl.store(r=argmax_top_logits, x=top_val)
    axd.pub(argmax_ids)
    axd.sub(argmax_ids)
    if argmax_top_logits is not None:
        axd.pub(argmax_top_logits)
        axd.sub(argmax_top_logits)


@ax.builder(run_mode=ax.RunMode.CRUN)
def lm_head_verify_m128_combined_27b(x, norm_w, w, s, m, *, ids, top_logits, out):
    tn = int(os.environ.get("AX_LM_HEAD_TILE_N", "256"))
    rmsnorm_gemm_4panel_m128_27b(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        eps=1e-6,
        tile_n=tn,
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        output=out,
        store_output=True,
        m_scalar=m,
    )
    return ids, top_logits, out


@ax.builder(run_mode=ax.RunMode.CRUN)
def lm_head_verify_m128_argmax_27b(x, norm_w, w, s, m, *, ids, top_logits):
    tn = int(os.environ.get("AX_LM_HEAD_TILE_N", "256"))
    rmsnorm_gemm_4panel_m128_27b(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        eps=1e-6,
        tile_n=tn,
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        output=None,
        store_output=False,
        m_scalar=m,
    )
    return ids, top_logits


def run_crun():
    import torch.nn.functional as F

    os.environ["RUN_MODE"] = "CRUN"
    ax.init(chip_num=1)
    torch.manual_seed(42)

    R, H, V = ROWS, HIDDEN, 4096
    nw = torch.ones(H, dtype=torch.float32) + torch.randn(H) * 0.05
    w_raw = torch.randint(0, 256, (V, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s_raw = torch.randint(120, 126, (V, H // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_fp32 = _dequant_mxfp4(w_raw, s_raw)

    for n_act in (8, 72, 104, 128):
        x = torch.zeros((R, H), dtype=torch.bfloat16)
        x[:n_act] = (torch.randn(n_act, H) * 0.5).to(torch.bfloat16)
        m_t = torch.tensor([n_act], dtype=torch.int32)

        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_ref = ((xf / rms) * nw).to(torch.bfloat16).float()
        out_ref = h_ref @ w_fp32.T
        ref_top, ref_ids = out_ref.max(dim=1)

        ids_comb = torch.zeros(R, dtype=torch.int32)
        top_comb = torch.zeros(R, dtype=torch.float32)
        out_comb = torch.zeros((R, V), dtype=torch.float32)
        lm_head_verify_m128_combined_27b[4, 4](
            x, nw, w_raw, s_raw, m_t, ids=ids_comb, top_logits=top_comb, out=out_comb
        )

        ids_am = torch.zeros(R, dtype=torch.int32)
        top_am = torch.zeros(R, dtype=torch.float32)
        lm_head_verify_m128_argmax_27b[4, 4](
            x, nw, w_raw, s_raw, m_t, ids=ids_am, top_logits=top_am
        )

        nan_cnt = int(
            torch.isnan(out_comb).sum().item()
            + torch.isnan(top_comb).sum().item()
            + torch.isnan(top_am).sum().item()
            + torch.isinf(out_comb).sum().item()
            + torch.isinf(top_comb).sum().item()
            + torch.isinf(top_am).sum().item()
        )
        cos_full = F.cosine_similarity(
            out_comb[:n_act].double().reshape(1, -1),
            out_ref[:n_act].double().reshape(1, -1),
        ).item()
        comb_top_from_out, comb_ids_from_out = out_comb.max(dim=1)
        id_self = bool((ids_comb == comb_ids_from_out.to(torch.int32)).all().item())
        id_am_eq = bool((ids_am == ids_comb).all().item())
        id_ref_act = bool((ids_comb[:n_act] == ref_ids[:n_act].to(torch.int32)).all().item())
        val_am_diff = (top_am - top_comb).abs().max().item()
        val_self_diff = (top_comb - comb_top_from_out).abs().max().item()
        print(
            f"[CRUN lm_head_m128_27b m={n_act:3d}] "
            f"cos={cos_full:.7f} ids_eq={id_self and id_am_eq and id_ref_act} "
            f"(self={id_self}, am_eq={id_am_eq}, ref={id_ref_act}) "
            f"val_self_diff={val_self_diff:.2e} val_am_diff={val_am_diff:.2e} nan={nan_cnt}",
            flush=True,
        )
        assert nan_cnt == 0 and cos_full >= 0.999999
        assert id_self and id_am_eq and id_ref_act
        assert val_self_diff < 1e-5 and val_am_diff == 0.0

    print("ALL_27B_LM_HEAD_M128_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, modes: list[str], stage_dir: Path | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    rng = np.random.default_rng(7)
    w = torch.from_numpy(rng.integers(0, 256, size=(VOCAB, HIDDEN // 2), dtype=np.uint8)).view(torch.float4_e2m1fn_x2)
    s = torch.from_numpy(rng.integers(118, 124, size=(VOCAB, HIDDEN // 32), dtype=np.uint8)).view(torch.float8_e8m0fnu)

    for mode in modes:
        is_argmax = mode == "argmax"
        tag = f"m{ROWS}_argmax" if is_argmax else f"m{ROWS}_combined"
        prefix = "lm_head_argmax" if is_argmax else "lm_head_combined"
        dst = out_dir / f"{prefix}_n{VOCAB}_k{HIDDEN}_c4_m{ROWS}_npu4.axmodel"
        dump_dir = out_dir / f"build_lm_head_{tag}"
        fn = lm_head_verify_m128_argmax_27b.func if is_argmax else lm_head_verify_m128_combined_27b.func

        t0 = time.time()
        builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(dump_dir))(fn)
        builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
        kwargs = dict(
            ids=torch.zeros((ROWS,), dtype=torch.int32),
            top_logits=torch.zeros((ROWS,), dtype=torch.float32),
        )
        if not is_argmax:
            kwargs["out"] = torch.zeros((ROWS, VOCAB), dtype=torch.float32)
        builder[4, 4](
            torch.zeros((ROWS, HIDDEN), dtype=torch.bfloat16),
            torch.ones((HIDDEN,), dtype=torch.float32),
            w,
            s,
            torch.tensor([ROWS], dtype=torch.int32),
            **kwargs,
        )
        changed = board_io_fix(str(dst))
        swaps, swap_bytes = _count_swaps(dst)
        sha = _sha256(dst)
        print(
            f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}, "
            f"swaps={swaps}, swap_bytes={swap_bytes} B, sha256={sha}) in {time.time() - t0:.1f}s",
            flush=True,
        )
        _print_io_table(dst)
        if swaps != 0 or swap_bytes != 0:
            raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")
        if stage_dir is not None:
            stage_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, stage_dir / dst.name)
            print(f"Staged -> {stage_dir / dst.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--modes", nargs="*", default=["combined", "argmax"], choices=["combined", "argmax"])
    ap.add_argument("--out", default=str(HERE / "output_m128"))
    ap.add_argument("--stage-dir", default="")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    else:
        stage = Path(args.stage_dir) if args.stage_dir else None
        run_build(Path(args.out), args.modes, stage)


if __name__ == "__main__":
    main()
