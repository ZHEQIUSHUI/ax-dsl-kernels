#!/usr/bin/env python3
"""Compile deterministic 4-core 36-layer FP8 (per-tensor scalar scale) headless prefill256."""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import torch

Q3VLFAM_ROOT = Path("/data/junda/work/qsmall/q3vlfam")
sys.path.insert(0, str(Q3VLFAM_ROOT / "kernels" / "qwen3vl8b"))
sys.path.insert(0, str(Q3VLFAM_ROOT / "kernels"))

import axnn.dsl as ax  # noqa: E402

_orig_matmul = ax.dsl.matmul
_replaced = [0]


def _det_matmul(*args, **kwargs):
    if kwargs.get("output_add_assign") and kwargs.get("r") is not None:
        _replaced[0] += 1
        dst = kwargs.pop("r")
        kwargs["output_add_assign"] = False
        out_dtype = kwargs.get("output_dtype", dst.dtype)
        part = _orig_matmul(*args, **kwargs)
        ax.dsl.add(dst, part, r=dst, output_dtype=out_dtype)
        return dst
    return _orig_matmul(*args, **kwargs)


ax.dsl.matmul = _det_matmul

from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
from sgl_kernel_axera.models.weights import block_arguments  # noqa: E402
import build_text as B  # noqa: E402
from whole_fill import _rename  # noqa: E402
import whole_prefill as _wp  # noqa: E402
from whole_prefill import _tile  # noqa: E402

_orig_dense_mlp = _wp.dense_mlp
_silu_exp_calls = [0]


def _dense_mlp_exp_silu(*args, **kwargs):
    _silu_exp_calls[0] += 1
    kwargs.setdefault("silu_mode", "exp")
    return _orig_dense_mlp(*args, **kwargs)


_wp.dense_mlp = _dense_mlp_exp_silu


def fp8_tensor_dummy(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    s = torch.ones((rows, 1), dtype=torch.float32)
    return w, s


def attention_weights_fp8():
    w = {
        "w_norm_attn": torch.ones(B.H, dtype=torch.float32),
        "w_norm_q": torch.ones(B.HEAD_DIM, dtype=torch.float32),
        "w_norm_k": torch.ones(B.HEAD_DIM, dtype=torch.float32),
    }
    for name, (rows, cols) in (
        ("q", (B.Q_HEADS * B.HEAD_DIM, B.H)),
        ("k", (B.KV_HEADS * B.HEAD_DIM, B.H)),
        ("v", (B.KV_HEADS * B.HEAD_DIM, B.H)),
        ("o", (B.H, B.Q_HEADS * B.HEAD_DIM)),
    ):
        w[f"w_{name}"], w[f"w_scale_{name}"] = fp8_tensor_dummy(rows, cols)
        w[f"w_scale2_{name}"] = torch.ones((1,), dtype=torch.float32)
        w[f"w_zeropoint_{name}"] = torch.zeros((1,), dtype=torch.bfloat16)
    return w


def mlp_weights_fp8():
    w = {
        "w_norm": torch.ones(B.H, dtype=torch.bfloat16),
        "input_permutation": torch.zeros((1,), dtype=torch.int32),
    }
    for i, (rows, cols) in enumerate(
        ((B.INTERMEDIATE, B.H), (B.INTERMEDIATE, B.H), (B.H, B.INTERMEDIATE)), 1
    ):
        w[f"w{i}"], w[f"w_scale{i}"] = fp8_tensor_dummy(rows, cols)
        w[f"w_scale2_{i}"] = torch.ones((1,), dtype=torch.float32)
        w[f"w_zp_scale{i}"] = torch.zeros((1,), dtype=torch.bfloat16)
    return w


def make_fp8_bank(layers: int = B.LAYERS, pages: int = B.PAGES):
    bank = [(None, attention_weights_fp8(), mlp_weights_fp8()) for _ in range(layers)]
    layout, weights = block_arguments(bank, "mlp", phases=1)
    layout = pickle.dumps(_rename(pickle.loads(layout), "b0_", "g0_b0_"), protocol=5)
    weights = {_rename(k, "b0_", "g0_b0_"): v for k, v in weights.items()}
    weights["g0_b0_kv"] = torch.empty(
        (layers, pages, 2, 256, B.KV_HEADS, B.HEAD_DIM), dtype=torch.bfloat16
    )
    return layout, weights


def forward_whole_headless_fp8(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    deepstack,
    ds_run,
    cos,
    sin,
    layouts,
    valid_tokens=None,
    **weights,
):
    rows = x.shape[0]
    assert rows == 256 and x.shape == output.shape
    _tile(
        x,
        position_ids,
        indptr,
        indices,
        last_page_len,
        cache_location,
        output,
        deepstack,
        cos,
        sin,
        layouts,
        weights,
    )
    return output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/data2/qsmall/qimg21/te/output/crun_fp8"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/data2/qsmall/qimg21/te/output/crun_cache_fp8"))
    ap.add_argument("--rows", type=int, default=256, choices=(256,))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    ax.init(chip_num=1)

    rows = args.rows
    layout, weights = make_fp8_bank(B.LAYERS, B.PAGES)
    weights["cos"], weights["sin"] = B.rope_tables(rows)
    weights["layouts"] = layout

    total_w_bytes = sum(
        v.numel() * v.element_size()
        for k, v in weights.items()
        if isinstance(v, torch.Tensor) and k.startswith("g0_b0_") and k != "g0_b0_kv"
    )
    print(f"[fp8_bank] weight banks total = {total_w_bytes / (1024**3):.3f} GiB", flush=True)

    ker = create_kernel(
        forward_whole_headless_fp8,
        weights,
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=args.cache_dir,
        dump_path=args.out_dir / "artifacts",
    )
    x = torch.zeros((rows, B.H), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 0], dtype=torch.int32)
    indices = torch.arange(B.PAGES, dtype=torch.int32)
    last = torch.tensor([0], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    deepstack = torch.zeros((5, rows, B.H), dtype=torch.bfloat16)
    ds_run = torch.ones((1,), dtype=torch.bfloat16)
    vt = torch.tensor([rows], dtype=torch.int32)

    t0 = time.time()
    art = Path(
        ker[4, 4].compile(
            x,
            pos,
            indptr,
            indices,
            last,
            loc,
            out,
            deepstack,
            ds_run,
            valid_tokens=vt,
            **weights,
        )
    )
    dt = time.time() - t0
    dst = args.out_dir / f"qwen3vl8b_prefill{rows}_headless_fp8_det.axmodel"
    shutil.copyfile(art, dst)

    meta = {
        "axmodel": str(dst),
        "bytes": dst.stat().st_size,
        "compile_s": round(dt, 2),
        "replaced_output_add_assign": _replaced[0],
        "silu_mode": "exp",
        "silu_exp_calls": _silu_exp_calls[0],
        "quant": "fp8_tensor",
        "rows": rows,
        "layers": B.LAYERS,
        "pages": B.PAGES,
        "weight_bytes": total_w_bytes,
    }
    (args.out_dir / f"qwen3vl8b_prefill{rows}_headless_fp8_det.meta.json").write_text(
        json.dumps(meta, indent=2)
    )
    print(
        f"COMPILED_FP8 {dt:.1f}s replaced_output_add_assign={_replaced[0]} silu_exp_calls={_silu_exp_calls[0]} -> {dst} ({dst.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
