"""Compile the paged text-encoder AXModels (256-token page, 32-page KV)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sglang_axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sgl-kernel-axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
# Local patched copy must win over sgl-kernel-axera/python/h3_text_kernels.
sys.path.insert(0, str(HERE))

RELEASE = Path("/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860/text_encoder")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "build" / "text_axmodels"))
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--rope-rows", type=int, default=8192)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx

    ax.init(chip_num=1, core_num=args.core_num)
    import h3_text_kernels as K
    import h3_text_kernels.attention.flash_attn as FA
    import h3_text_kernels.mlp as MLP
    import h3_text_kernels.vocab_embedding as VE

    builders = []
    for module in (FA, MLP, VE):
        for value in vars(module).values():
            if isinstance(value, KernelBuilder) and value not in builders:
                builders.append(value)
    for b in builders:
        b.run_mode = ax.RunMode.BRUN
        b.enable_cache = True
        b.cache_path = out
        b.dump_path = out.parent / "compile_dumps" / b.func.__name__
        b.dump_path.mkdir(parents=True, exist_ok=True)

    original = KernelBuilder.__call__
    compiled: list[dict] = []
    seen: set[str] = set()

    def compile_only(self, *launch_args, **launch_kwargs):
        self.process_io(*launch_args, **launch_kwargs)
        self._initialize_cache_metadata(using_compile_api=True)
        self._enable_cross_block_idma_prefetch = (
            os.getenv("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "1") == "1"
        )
        key = self.gen_cache_key()
        ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        signature = {
            "inputs": [[list(ctx.inputs[n].shape), str(ctx.inputs[n].dtype)] for n in ctx.input_names],
            "input_names": list(ctx.input_names),
            "outputs": [[list(ctx.outputs[n].shape), str(ctx.outputs[n].dtype)] for n in ctx.output_names],
            "output_names": list(ctx.output_names),
        }
        bound = inspect.signature(self.func).bind(*launch_args, **launch_kwargs)
        bound.apply_defaults()
        has_history = bool(bound.arguments.get("has_history", True))
        deepstack = bound.arguments.get("post_residual_addition") is not None
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[text-compile] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            ctx.tensors.clear(); ctx.inputs.clear(); ctx.outputs.clear(); ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[text-compile] {self.func.__name__} -> {path.name} {path.stat().st_size} B", flush=True)
        if key not in seen:
            seen.add(key)
            compiled.append({"kernel": self.func.__name__, "path": str(path),
                             "bytes": path.stat().st_size, "cache_key": key,
                             "has_history": has_history, "deepstack": deepstack,
                             "signature": signature})
        return None

    KernelBuilder.__call__ = compile_only
    try:
        from h3_text_paged_weights import ReleaseTextWeights
        from h3_text_paged import H3TextPagedRunner

        weights = ReleaseTextWeights(RELEASE)
        runner = H3TextPagedRunner(weights, num_layers=args.layers,
                                   core_num=args.core_num, device="cpu")
        torch.manual_seed(0)
        # Two pages and two layers cover all four static graphs:
        # layer 0 drops deepstack, layer 1 adds it; page 0 skips history,
        # page 1 executes the history loop.
        ids = torch.randint(0, 1000, (512,), dtype=torch.int32)
        pos = torch.zeros((512, 3), dtype=torch.int32)
        pos[:, 0] = torch.arange(512)
        pos[:, 1] = pos[:, 0]
        pos[:, 2] = pos[:, 0]
        vrows = torch.cat((torch.arange(10, 74), torch.arange(266, 330)))
        vfeat = torch.randn((128, 5120), dtype=torch.bfloat16)
        ds = [torch.randn((128, 5120), dtype=torch.bfloat16) for _ in range(3)]
        t0 = time.time()
        out_hidden = runner.encode(ids, pos, vision_rows=vrows, vision_features=vfeat,
                                   deepstack_features=ds, rope_rows=args.rope_rows)
        print(f"[text-compile] traced {args.layers} layers {time.time()-t0:.1f}s "
              f"out={tuple(out_hidden.shape)}", flush=True)
        manifest = {
            "mode": "BRUN compile-only, paged text encoder",
            "page_tokens": 256,
            "kv_capacity_pages": 32,
            "rope_rows": args.rope_rows,
            "mrope_section": [24, 20, 20],
            "mrope_interleaved": True,
            "layers_traced": args.layers,
            "models": compiled,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print("COMPILED", json.dumps(manifest, indent=1), flush=True)
    finally:
        KernelBuilder.__call__ = original


if __name__ == "__main__":
    main()
