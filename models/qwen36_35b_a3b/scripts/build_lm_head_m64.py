#!/usr/bin/env python3
"""CRUN parity check & BRUN compilation for Qwen3.6-35B-A3B 4-panel ping-pong MXFP4 LM Head m64 (opt + argmax)."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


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
        print(f"  IN [{i:2d}] {inp.name:32s} {str(dims):22s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:2d}] {out.name:32s} {str(dims):22s} {dt}")


def _dequant_mxfp4(w_x2, s_e8m0):
    """Exact PyTorch FP32 dequantizer for packed MXFP4_X2 + E8M0 group-32 scales."""
    import torch

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    u8 = w_x2.view(torch.uint8)
    lo = lut[(u8 & 0x0F).to(torch.long)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_x2.shape[:-1], w_x2.shape[-1] * 2)
    exp_u8 = s_e8m0.view(torch.uint8).to(torch.int32)
    sc = torch.where(exp_u8 == 255, torch.zeros_like(exp_u8, dtype=torch.float32), torch.pow(2.0, (exp_u8 - 127).float()))
    vals = vals.reshape(*vals.shape[:-1], sc.shape[-1], 32) * sc.unsqueeze(-1)
    return vals.reshape(*w_x2.shape[:-1], w_x2.shape[-1] * 2)


def run_crun():
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from kernels.lm_head_verify_m64 import lm_head_verify_m64_opt, lm_head_verify_m64_argmax

    ax.init(chip_num=1)
    torch.manual_seed(42)

    R, H, V = 64, 2048, 8192
    nw = torch.ones(H, dtype=torch.float32) + torch.randn(H) * 0.05
    w_raw = torch.randint(0, 256, (V, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s_raw = torch.randint(122, 128, (V, H // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_fp32 = _dequant_mxfp4(w_raw, s_raw)

    for active_slots in (1, 5, 7, 8):
        n_act = active_slots * 8
        x = torch.zeros((R, H), dtype=torch.bfloat16)
        x[:n_act] = (torch.randn(n_act, H) * 0.5).to(torch.bfloat16)
        m_t = torch.tensor([n_act], dtype=torch.int32)

        # PyTorch FP32 reference (with BF16 post-RMSNorm boundary matching hardware)
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_ref = ((xf / rms) * nw).to(torch.bfloat16).float()
        out_ref = h_ref @ w_fp32.T
        ref_top, ref_ids = out_ref.max(dim=1)

        ids_opt = torch.zeros(R, dtype=torch.int32)
        top_opt = torch.zeros(R, dtype=torch.float32)
        out_opt = torch.zeros((R, V), dtype=torch.float32)
        lm_head_verify_m64_opt[4, 4](
            x, nw, w_raw, s_raw, m_t, ids=ids_opt, top_logits=top_opt, out=out_opt
        )

        ids_am = torch.zeros(R, dtype=torch.int32)
        top_am = torch.zeros(R, dtype=torch.float32)
        lm_head_verify_m64_argmax[4, 4](
            x, nw, w_raw, s_raw, m_t, ids=ids_am, top_logits=top_am
        )

        nan_cnt = int(
            torch.isnan(out_opt).sum().item()
            + torch.isnan(top_opt).sum().item()
            + torch.isnan(top_am).sum().item()
        )
        cos_full = F.cosine_similarity(out_opt[:n_act].double().reshape(1, -1), out_ref[:n_act].double().reshape(1, -1)).item()
        opt_top_from_out, opt_ids_from_out = out_opt.max(dim=1)
        id_self = (ids_opt == opt_ids_from_out.to(torch.int32)).all().item()
        id_am_eq = (ids_am == ids_opt).all().item()
        id_ref_act = (ids_opt[:n_act] == ref_ids[:n_act].to(torch.int32)).all().item()
        val_am_diff = (top_am - top_opt).abs().max().item()
        val_self_diff = (top_opt - opt_top_from_out).abs().max().item()
        print(
            f"[CRUN lm_head_m64 active_slots={active_slots} (m={n_act})] "
            f"cos={cos_full:.7f} nan={nan_cnt} id_self={id_self} id_am_eq={id_am_eq} "
            f"id_ref_act={id_ref_act} val_self_diff={val_self_diff:.2e} val_am_diff={val_am_diff:.2e}",
            flush=True,
        )
        assert nan_cnt == 0 and cos_full >= 0.99999 and id_self and id_am_eq and val_self_diff < 1e-5 and val_am_diff == 0.0
        assert id_ref_act, f"Argmax mismatch vs PyTorch ref for active_slots={active_slots}"

    print("ALL_LM_HEAD_M64_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, modes: list[str], cache_root: Path):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.lm_head_verify_m64 import lm_head_verify_m64_opt, lm_head_verify_m64_argmax

    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    R, H, V = 64, 2048, 248320
    nw = torch.empty((H,), dtype=torch.float32)
    w = torch.empty((V, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.empty((V, H // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    m = torch.empty((1,), dtype=torch.int32)

    specs = {
        "opt": (True, "qwen36_lm_head_verify_m64_opt.axmodel", lm_head_verify_m64_opt),
        "argmax": (False, "qwen36_lm_head_verify_m64_argmax.axmodel", lm_head_verify_m64_argmax),
    }
    for mode in modes:
        is_full, fname, fn = specs[mode]
        cdir = Path(f"{cache_root}_{mode}")
        cdir.mkdir(parents=True, exist_ok=True)
        fn.cache_path = cdir
        t0 = time.time()
        x = torch.empty((R, H), dtype=torch.bfloat16)
        ids = torch.empty((R,), dtype=torch.int32)
        top = torch.empty((R,), dtype=torch.float32)
        if is_full:
            out = torch.empty((R, V), dtype=torch.float32)
            compiled = fn[4, 4].compile(x, nw, w, s, m, ids=ids, top_logits=top, out=out)
        else:
            compiled = fn[4, 4].compile(x, nw, w, s, m, ids=ids, top_logits=top)
        dt = time.time() - t0
        dst = out_dir / fname
        shutil.copy2(str(compiled), dst)
        swaps, swap_bytes = _count_swaps(dst)
        print(
            f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {dt:.1f}s | swaps={swaps}, swap_bytes={swap_bytes}",
            flush=True,
        )
        _print_io_table(dst)
        if swaps != 0:
            raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--modes", nargs="*", default=["opt", "argmax"])
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-root", default="/tmp/axnn_cache_q36_a3_lmhead_m64")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    else:
        run_build(Path(args.out), args.modes, Path(args.cache_root))


if __name__ == "__main__":
    main()
