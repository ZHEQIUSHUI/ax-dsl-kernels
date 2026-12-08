"""Host-compile one LoRA-capable DiT block tier without a board."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block


def bf16_bits_tensor(bits: np.ndarray) -> torch.Tensor:
    shape = bits.shape
    return torch.from_numpy(np.ascontiguousarray(bits)).view(torch.bfloat16).reshape(shape)


def load_factors(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            result[f"lora_a_{projection}"] = bf16_bits_tensor(packed[f"{projection}.A"])
            result[f"lora_b_{projection}"] = bf16_bits_tensor(packed[f"{projection}.B"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--used", type=int, required=True)
    parser.add_argument("--padded", type=int, required=True)
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "ref_round4")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--runtime-granule", type=int)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if args.runtime_granule is not None:
        os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.runtime_granule)

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = args.out
    builder.dump_path = args.out.parent / "compile_dumps" / args.label
    builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    K.ensure_brun_session = lambda: None
    result = {
        "mode": "BRUN compile-only LoRA DiT block",
        "label": args.label,
        "size": args.size,
        "used": args.used,
        "padded": args.padded,
        "ref_dir": str(args.ref_dir),
        "pack": str(args.pack),
        "runtime_granule": args.runtime_granule,
        "models": [],
    }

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
            "input_names": list(chip_ctx.input_names),
            "outputs": [
                [list(chip_ctx.outputs[name].shape), str(chip_ctx.outputs[name].dtype)]
                for name in chip_ctx.output_names
            ],
            "output_names": list(chip_ctx.output_names),
        }
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[compile-lora] reuse {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[compile-lora] wrote {path.name} {path.stat().st_size} B", flush=True)
        result["models"].append(
            {
                "kernel": self.func.__name__,
                "path": str(path),
                "host_cache_key": key,
                "signature": signature,
                "bytes": path.stat().st_size,
                "lora_rank": int(lora["lora_a_qkv"].shape[0]),
            }
        )
        return None

    KernelBuilder.__call__ = compile_only
    try:
        ref = torch.load(
            args.ref_dir / f"{args.size}_block0.pt", map_location="cpu", weights_only=False
        )
        block = block_runtime_args(load_block(0))
        adaln = load_adaln()[0]["blocks"][0]
        params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln)
        x = torch.zeros((args.padded, 5376), dtype=torch.bfloat16)
        source = ref["x"][0].to(torch.bfloat16)
        rows = min(args.used, source.shape[0])
        x[:rows] = source[:rows]
        combined = torch.zeros(args.padded, dtype=torch.int64)
        combined[:rows] = ref["adaln_indices"][:rows]
        rope = build_padded_rope(ref, args.used, args.padded)
        bounds = torch.tensor((0, args.used, args.padded), dtype=torch.int32)
        lora = load_factors(args.pack)
        t0 = time.time()
        K.run_minimax_h3_dit_block(
            x,
            adaln_input(load_adaln()[0]),
            combined,
            block["norm1_weight"],
            block["norm2_weight"],
            block["qkv_weight"],
            block["q_norm_weight"],
            block["k_norm_weight"],
            block["out_weight"],
            block["fc1_weight"],
            block["fc2_weight"],
            qkv_scale=block["qkv_scale"],
            qkv_scale2=block["qkv_scale2"],
            out_scale=block["out_scale"],
            out_scale2=block["out_scale2"],
            fc1_scale=block["fc1_scale"],
            fc1_scale2=block["fc1_scale2"],
            fc2_scale=block["fc2_scale"],
            fc2_scale2=block["fc2_scale2"],
            cu_seqlens=bounds,
            rope_cache=rope,
            adaln_params=params,
            core_num=args.core_num,
            **lora,
        )
        result["seconds"] = time.time() - t0
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session

    result["pack_sha256"] = hashlib.sha256(args.pack.read_bytes()).hexdigest()
    (args.out / "manifest_lora.json").write_text(json.dumps(result, indent=1))
    print("COMPILED_LORA", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
