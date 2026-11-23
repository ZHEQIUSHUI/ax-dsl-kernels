"""Compile only the text-MLP graph for fast determinism iterations."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sglang_axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sgl-kernel-axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, str(HERE))

RELEASE = Path("/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860/text_encoder")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    import importlib
    import h3_text_kernels as K
    MLP = importlib.import_module("h3_text_kernels.mlp")
    from h3_text_paged import ReleaseTextWeights

    builder = MLP.mlp_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = out
    builder.dump_path = out.parent / "compile_dumps" / "mlp_kernel"
    builder.dump_path.mkdir(parents=True, exist_ok=True)

    weights = ReleaseTextWeights(RELEASE)
    mlp_w = dict(weights.layer_weights(args.layer)["mlp"])
    wpqs = mlp_w.pop("w_pqs_down", None)
    x = torch.randn((1, 256, 5120), dtype=torch.bfloat16)
    output = torch.zeros_like(x)
    weights_ordered = [mlp_w[name] for name in MLP.MLP_WEIGHT_NAMES]
    launch_args = (x, *weights_ordered, None, output, [256])
    model_path = builder[4, 4].compile(*launch_args, w_pqs_down=wpqs)
    print("MLP_MODEL", model_path, Path(model_path).stat().st_size, flush=True)


if __name__ == "__main__":
    main()
