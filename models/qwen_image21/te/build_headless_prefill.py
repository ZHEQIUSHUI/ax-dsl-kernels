#!/usr/bin/env python3
"""Build deterministic headless 36-layer NVFP4 or FP8 prefill kernel for Qwen-Image-2.1 text encoder.

Wraps `whole_prefill._tile` from q3vlfam without final RMSNorm or lm_head, returning the pre-norm
last-layer hidden states `[256, 4096] bf16` with 3D M-RoPE cos/sin and 5-plane DeepStack support.

Supported language tower quantization modes:
  - `nvfp4`: reuses the 36-layer Qwen3-VL-8B NVFP4 weight bank (3.640 GiB)
  - `fp8_tensor`: per-tensor scalar-scale FP8 E4M3 weight bank (6.470 GiB, matching upstream
    `sgl_kernel_axera` `fp8_weight_gemm` / `prefill_attention` / `dense_mlp`)

Determinism note: on 4-core AX8860 silicon, `ax.dsl.matmul(..., output_add_assign=True, r=dst)`
across multiple K=1024 IC waves exhibits run-to-run BF16 non-determinism. By default
(`--deterministic`), this builder replaces `output_add_assign=True` with explicit
`matmul(..., output_add_assign=False)` followed by `ax.dsl.add(dst, part, r=dst)`.
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import torch

import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.weights import block_arguments


def install_deterministic_matmul_wrapper() -> list[int]:
    """Replace `output_add_assign=True` matmuls with explicit `ax.dsl.add` for silicon bit-exactness."""
    orig_matmul = ax.dsl.matmul
    replaced_count = [0]

    def _det_matmul(*args, **kwargs):
        if kwargs.get("output_add_assign") and kwargs.get("r") is not None:
            replaced_count[0] += 1
            dst = kwargs.pop("r")
            kwargs["output_add_assign"] = False
            out_dtype = kwargs.get("output_dtype", dst.dtype)
            part = orig_matmul(*args, **kwargs)
            ax.dsl.add(dst, part, r=dst, output_dtype=out_dtype)
            return dst
        return orig_matmul(*args, **kwargs)

    ax.dsl.matmul = _det_matmul
    return replaced_count


def _fp8_tensor_dummy(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros((rows, cols), dtype=torch.float8_e4m3fn), torch.ones((rows, 1), dtype=torch.float32)


def make_fp8_tensor_bank(B, rename_fn, layers: int, pages: int):
    """Build 36-layer per-tensor FP8 weight bank matching sgl_kernel_axera scalar-scale FP8 ABI."""
    def attn_w():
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
            w[f"w_{name}"], w[f"w_scale_{name}"] = _fp8_tensor_dummy(rows, cols)
            w[f"w_scale2_{name}"] = torch.ones((1,), dtype=torch.float32)
            w[f"w_zeropoint_{name}"] = torch.zeros((1,), dtype=torch.bfloat16)
        return w

    def mlp_w():
        w = {
            "w_norm": torch.ones(B.H, dtype=torch.bfloat16),
            "input_permutation": torch.zeros((1,), dtype=torch.int32),
        }
        for i, (rows, cols) in enumerate(
            ((B.INTERMEDIATE, B.H), (B.INTERMEDIATE, B.H), (B.H, B.INTERMEDIATE)), 1
        ):
            w[f"w{i}"], w[f"w_scale{i}"] = _fp8_tensor_dummy(rows, cols)
            w[f"w_scale2_{i}"] = torch.ones((1,), dtype=torch.float32)
            w[f"w_zp_scale{i}"] = torch.zeros((1,), dtype=torch.bfloat16)
        return w

    bank = [(None, attn_w(), mlp_w()) for _ in range(layers)]
    layout, weights = block_arguments(bank, "mlp", phases=1)
    layout = pickle.dumps(rename_fn(pickle.loads(layout), "b0_", "g0_b0_"), protocol=5)
    weights = {rename_fn(k, "b0_", "g0_b0_"): v for k, v in weights.items()}
    weights["g0_b0_kv"] = torch.empty(
        (layers, pages, 2, 256, B.KV_HEADS, B.HEAD_DIM), dtype=torch.bfloat16
    )
    return layout, weights


def make_headless_forward(tile_fn):
    def forward_whole_headless(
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
        tile_fn(
            x, position_ids, indptr, indices, last_page_len, cache_location,
            output, deepstack, cos, sin, layouts, weights,
        )
        return output

    return forward_whole_headless


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q3vlfam-root", type=Path, default=Path("/data/junda/work/qsmall/q3vlfam"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--rows", type=int, default=256, choices=(256,))
    ap.add_argument("--quant", choices=("nvfp4", "fp8_tensor"), default="fp8_tensor")
    ap.add_argument("--no-deterministic", action="store_true", help="Keep original output_add_assign=True path")
    ap.add_argument("--silu-mode", choices=("exp", "lut"), default="exp", help="MLP SiLU implementation (exp avoids [-10,10] LUT clamp)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    replaced = [0]
    if not args.no_deterministic:
        replaced = install_deterministic_matmul_wrapper()

    sys.path.insert(0, str(args.q3vlfam_root / "kernels" / "qwen3vl8b"))
    sys.path.insert(0, str(args.q3vlfam_root / "kernels"))
    import build_text as B  # noqa: E402
    from whole_fill import _rename, make_bank  # noqa: E402
    import whole_prefill as _wp  # noqa: E402
    from whole_prefill import _tile  # noqa: E402

    if args.silu_mode == "exp":
        _orig_dense_mlp = _wp.dense_mlp

        def _dense_mlp_exp_silu(*d_args, **d_kwargs):
            d_kwargs.setdefault("silu_mode", "exp")
            return _orig_dense_mlp(*d_args, **d_kwargs)

        _wp.dense_mlp = _dense_mlp_exp_silu

    out_dir = args.out_dir
    cache_dir = args.cache_dir or (out_dir / "cache")
    dump_dir = out_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    ax.init(chip_num=1)

    rows = args.rows
    if args.quant == "fp8_tensor":
        layout, weights = make_fp8_tensor_bank(B, _rename, B.LAYERS, B.PAGES)
        out_name = f"qwen3vl8b_prefill{rows}_headless_fp8_det.axmodel"
    else:
        layout, weights = make_bank(B, B.LAYERS, B.PAGES)
        out_name = f"qwen3vl8b_prefill{rows}_headless.axmodel"
    weights["cos"], weights["sin"] = B.rope_tables(rows)
    weights["layouts"] = layout

    fwd = make_headless_forward(_tile)
    ker = create_kernel(
        fwd, weights, run_mode=ax.RunMode.CRUN, enable_cache=True,
        cache_path=cache_dir, dump_path=dump_dir,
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
    art = Path(ker[4, 4].compile(
        x, pos, indptr, indices, last, loc, out, deepstack, ds_run,
        valid_tokens=vt, **weights,
    ))
    dst = out_dir / out_name
    shutil.copyfile(art, dst)
    print(
        f"[build] {dst.name} ({dst.stat().st_size} B, quant={args.quant}, silu_mode={args.silu_mode}, replaced_output_add_assign={replaced[0]}) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
