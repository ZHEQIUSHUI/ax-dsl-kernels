"""Compile the text-encoder embedding/attention/MLP kernels for AX8860.

The traced launch uses the real prompt and the real layer-0 checkpoint, exactly
like ``scripts/crun_text_layer.py``.  No kernel output is executed during this
host-side compile.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE / "npu" / "axnn"))
sys.path.insert(0, str(HERE / "npu" / "sgl-kernel-axera" / "python"))
sys.path.insert(0, str(HERE / "npu" / "sglang_axera" / "python"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "board_pkg" / "axmodels_text"))
    parser.add_argument("--core-num", type=int, default=4)
    args = parser.parse_args()
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx

    ax.init(chip_num=1, core_num=args.core_num)
    from h3_text_kernels.attention import flash_attn

    mlp_mod = importlib.import_module("h3_text_kernels.mlp")
    vocab_embedding = importlib.import_module("h3_text_kernels.vocab_embedding")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builders = []
    for module in (flash_attn, mlp_mod, vocab_embedding):
        for value in vars(module).values():
            if isinstance(value, KernelBuilder) and value not in builders:
                builders.append(value)
    for builder in builders:
        builder.run_mode = ax.RunMode.BRUN
        builder.enable_cache = True
        builder.cache_path = out
        builder.dump_path = out.parent / "compile_dumps" / builder.func.__name__
        builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    compiled: list[dict] = []
    seen: set[str] = set()

    def compile_only(self, *launch_args, **launch_kwargs):
        self.process_io(*launch_args, **launch_kwargs)
        self._initialize_cache_metadata(using_compile_api=True)
        self._enable_cross_block_idma_prefetch = (
            os.getenv("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "1") == "1"
        )
        key = self.gen_cache_key()
        chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        signature = {
            "inputs": [
                [list(chip_ctx.inputs[name].shape), str(chip_ctx.inputs[name].dtype)]
                for name in chip_ctx.input_names
            ],
            "outputs": [
                [list(chip_ctx.outputs[name].shape), str(chip_ctx.outputs[name].dtype)]
                for name in chip_ctx.output_names
            ],
        }
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[compile-text] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[compile-text] {self.func.__name__} -> {path.name} {path.stat().st_size} B", flush=True)
        if key not in seen:
            seen.add(key)
            compiled.append(
                {
                    "kernel": self.func.__name__,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "cache_key": key,
                    "signature": signature,
                }
            )
        return None

    ref = torch.load(HERE / "ref" / "text_nvfp4_layer0.pt", map_location="cpu", weights_only=False)
    ids = ref["input_ids"].reshape(-1).to(torch.int64)

    KernelBuilder.__call__ = compile_only
    try:
        from h3img_text.h3_text_llm_axera import H3TextLLMAxera
        from h3img_text.native_weights import NativeTextWeights

        checkpoint = NativeTextWeights("/data/junda/hf/MiniMax-H3-Image/text_encoder")
        runner = H3TextLLMAxera(checkpoint, num_layers=1, device="cpu", core_num=args.core_num)
        t0 = time.time()
        runner.encode(ids)
        print(f"[compile-text] traced embedding + layer0 in {time.time() - t0:.1f}s", flush=True)
    finally:
        KernelBuilder.__call__ = original_call

    manifest = {
        "mode": "BRUN compile-only, text encoder path",
        "sequence": {"tokens": int(ids.numel()), "padded": 256, "layers": 50},
        "weight_stats": checkpoint.records,
        "models": compiled,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("COMPILED", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
