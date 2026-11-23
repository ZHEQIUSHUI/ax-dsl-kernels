"""Run one paged text MLP in isolation and save a bitwise-comparable result."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sglang_axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sgl-kernel-axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, str(HERE))

RELEASE = Path("/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860/text_encoder")
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _from_blocked(blocked: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Undo the cuBLAS 128x4 scale swizzle used by the released weights."""
    raw = blocked.view(torch.uint8).numpy()
    n_row_blocks = (rows + 127) // 128
    n_col_blocks = (cols + 3) // 4
    step1 = raw.reshape(-1, 32, 16)
    step2 = np.ascontiguousarray(step1.reshape(-1, 32, 4, 4).transpose(0, 2, 1, 3))
    step3 = step2.reshape(n_row_blocks, n_col_blocks, 4, 32, 4)
    step4 = np.ascontiguousarray(
        step3.reshape(n_row_blocks, n_col_blocks, 128, 4).transpose(0, 2, 1, 3)
    )
    logical = np.ascontiguousarray(step4.reshape(n_row_blocks * 128, n_col_blocks * 4)[:rows, :cols])
    return torch.from_numpy(logical).view(torch.float8_e4m3fn).float()


def _dequant(packed: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    out_channels, packed_cols = raw.shape
    codes = torch.empty((out_channels, packed_cols * 2), dtype=torch.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = raw >> 4
    values = FP4_LUT[codes.long()]
    groups = packed_cols * 2 // 16
    group_scale = _from_blocked(scale, out_channels, groups)
    return (values.reshape(out_channels, groups, 16) * group_scale[:, :, None]
            * scale2.float()).reshape(out_channels, packed_cols * 2).to(torch.bfloat16)


def _torch_reference(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    w1 = _dequant(w["w1"], w["w_scale1"], w["w_scale2_1"])
    w2 = _dequant(w["w2"], w["w_scale2"], w["w_scale2_2"])
    w3 = _dequant(w["w3"], w["w_scale3"], w["w_scale2_3"])
    xf = x.float()
    norm = ((xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))
            * w["w_norm"].float()).to(torch.bfloat16)
    gate = F.linear(norm, w1)
    up = F.linear(norm, w2)
    hidden = (F.silu(gate) * up).to(torch.bfloat16)
    return (F.linear(hidden, w3) + x).to(torch.bfloat16)


def _stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    a, b = got.double().flatten(), want.double().flatten()
    return {
        "cos": float((a * b).sum() / (a.norm() * b.norm())),
        "rel_l2": float((a - b).norm() / b.norm()),
        "max_abs": float((a - b).abs().max()),
        "rms_got": float(a.square().mean().sqrt()),
        "rms_want": float(b.square().mean().sqrt()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--axmodels", default=str(ROOT / "build" / "text_axmodels_v5"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    os.environ.setdefault("RUN_MODE", "CRUN")
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    from h3_text_paged import H3TextPagedRunner, ReleaseTextWeights

    weights = ReleaseTextWeights(RELEASE)
    runner = H3TextPagedRunner(weights, num_layers=1, core_num=4, device="cpu",
                               axmodel_dir=args.axmodels)
    gen = torch.Generator().manual_seed(args.seed)
    x = torch.randn((1, 256, 5120), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    with runner.cache.resident(
        f"qwen3vl.layer.{args.layer}", weights.layer_weights(args.layer)
    ) as staged:
        mlp_w = dict(staged["mlp"])
        wpqs = mlp_w.pop("w_pqs_down", None)
        outputs = []
        for run_index in range(args.repeat):
            output = torch.zeros_like(x)
            runner.K.mlp(SimpleNamespace(x=x, residual=None, w_pqs_down=wpqs, **mlp_w), output)
            outputs.append(output.contiguous().clone())
    reference = _torch_reference(x, mlp_w)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hashes = []
    for output in outputs:
        raw = output.view(torch.uint16).numpy().tobytes()
        hashes.append({"md5": hashlib.md5(raw).hexdigest(),
                       "sha256": hashlib.sha256(raw).hexdigest()})
    output = outputs[-1]
    torch.save({"x": x, "output": output, "outputs": outputs,
                "reference": reference, "layer": args.layer}, out)
    print(json.dumps({
        "out": str(out),
        "repeat": args.repeat,
        "hashes": hashes,
        "same_process_bitwise": all(item["md5"] == hashes[0]["md5"] for item in hashes),
        "shape": list(output.shape),
        "rms": float(output.float().square().mean().sqrt()),
        "max_abs": float(output.float().abs().max()),
        "vs_torch": _stats(output, reference),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
