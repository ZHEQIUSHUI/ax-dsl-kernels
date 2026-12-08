"""Compile the 256-row DiT context-projection AXModel."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "context_proj_axmodels"))
    ap.add_argument("--core-num", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    import context_proj

    ax.init(chip_num=1, core_num=args.core_num)
    builder = context_proj.minimax_h3_context_proj
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = out
    builder.dump_path = out.parent / "compile_dumps" / builder.func.__name__
    builder.dump_path.mkdir(parents=True, exist_ok=True)

    original = KernelBuilder.__call__
    compiled: list[dict] = []

    def compile_only(self, *launch_args, **launch_kwargs):
        self.process_io(*launch_args, **launch_kwargs)
        self._initialize_cache_metadata(using_compile_api=True)
        self._enable_cross_block_idma_prefetch = (
            os.getenv("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "1") == "1"
        )
        key = self.gen_cache_key()
        chip = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        signature = {
            "inputs": [[list(chip.inputs[n].shape), str(chip.inputs[n].dtype)]
                       for n in chip.input_names],
            "input_names": list(chip.input_names),
            "outputs": [[list(chip.outputs[n].shape), str(chip.outputs[n].dtype)]
                        for n in chip.output_names],
            "output_names": list(chip.output_names),
        }
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[context-proj] reuse {key[:12]}", flush=True)
        else:
            chip.tensors.clear(); chip.inputs.clear(); chip.outputs.clear(); chip.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[context-proj] -> {path.name} {path.stat().st_size} B", flush=True)
        compiled.append({"kernel": self.func.__name__, "path": str(path),
                         "file": path.name, "bytes": path.stat().st_size,
                         "cache_key": key, "signature": signature})
        return None

    KernelBuilder.__call__ = compile_only
    try:
        x = torch.zeros((256, 5120), dtype=torch.bfloat16)
        weight = torch.zeros((5376, 5120), dtype=torch.bfloat16)
        bias = torch.zeros((5376,), dtype=torch.bfloat16)
        output = torch.zeros((256, 5376), dtype=torch.bfloat16)
        t0 = time.time()
        context_proj.minimax_h3_context_proj[args.core_num, 1](x, weight, bias, output)
        print(f"[context-proj] compile {time.time()-t0:.1f}s", flush=True)
    finally:
        KernelBuilder.__call__ = original

    manifest = {"mode": "BRUN compile-only", "models": compiled}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("COMPILED_CONTEXT_PROJ", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
