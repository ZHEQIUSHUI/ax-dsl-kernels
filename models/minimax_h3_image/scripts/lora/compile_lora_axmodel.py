"""Compile one LoRA-capable DiT block per padded sequence tier and rank tier."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
H3IMG = Path("/data/junda/work/qsmall/h3img")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, str(TASK))

from payload_io import adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block  # noqa: E402


def bf16_bits(value: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(value)).view(torch.bfloat16)


def load_pack(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            result[f"lora_a_{projection}"] = bf16_bits(packed[f"{projection}.A"])
            result[f"lora_b_{projection}"] = bf16_bits(packed[f"{projection}.B"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default=str(TASK / "packs/block0_character_r16.npz"))
    parser.add_argument("--out", default=str(TASK / "axmodels_host_lora"))
    parser.add_argument("--sizes", default="1024")
    parser.add_argument("--base", action="store_true", help="compile the no-LoRA variant with this worktree's kernel code")
    parser.add_argument("--padded", type=int, default=0, help="override padded tier (for example 1280 fast path)")
    parser.add_argument("--host-bounds", action="store_true", help="compile with a host cu_seqlens tuple")
    parser.add_argument("--core-num", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    builders = [
        value
        for value in vars(K).values()
        if isinstance(value, KernelBuilder)
    ]
    for builder in builders:
        builder.run_mode = ax.RunMode.BRUN
        builder.enable_cache = True
        builder.cache_path = out
        builder.dump_path = out.parent / "compile_dumps" / builder.func.__name__
        builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    K.ensure_brun_session = lambda: None
    compiled: list[dict] = []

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
            print(f"[lora-compile] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[lora-compile] {self.func.__name__} -> {path.name} {path.stat().st_size} B", flush=True)
        if not any(row["cache_key"] == key for row in compiled):
            compiled.append(
                {
                    "kernel": self.func.__name__,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "cache_key": key,
                    "signature": signature,
                    "lora_rank": None if args.base else lora_rank,
                }
            )
        return None

    KernelBuilder.__call__ = compile_only
    try:
        adaln = load_adaln()
        block = block_runtime_args(load_block(0))
        params = tuple(
            value.detach().to(torch.bfloat16).contiguous() for value in adaln[0]["blocks"][0]
        )
        lora = {} if args.base else load_pack(Path(args.pack))
        lora_rank = None
        if lora:
            lora_rank = int(lora["lora_a_qkv"].shape[0])
            expected = {
                "lora_a_qkv": (lora_rank, 5376),
                "lora_b_qkv": (21504, lora_rank),
                "lora_a_out": (lora_rank, 7168),
                "lora_b_out": (5376, lora_rank),
                "lora_a_fc1": (lora_rank, 5376),
                "lora_b_fc1": (28672, lora_rank),
                "lora_a_fc2": (lora_rank, 14336),
                "lora_b_fc2": (5376, lora_rank),
            }
            for name, shape in expected.items():
                if tuple(lora[name].shape) != shape:
                    raise ValueError(
                        f"{name}: expected {shape} for R_max={lora_rank}, got {tuple(lora[name].shape)}"
                    )
        for size in (int(value) for value in args.sizes.split(",")):
            image_tokens = (size // 32) ** 2
            used = 51 + image_tokens
            if args.padded:
                padded = args.padded
            else:
                fast = max((used + 63) // 64 * 64, (used + 255) // 256 * 256)
                padded = fast + (-fast) % 512
            ref = torch.load(H3IMG / "ref" / f"{size}_block0.pt", map_location="cpu", weights_only=False)
            x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
            x[:used] = ref["x"][0].to(torch.bfloat16)
            combined = torch.zeros(padded, dtype=torch.int64)
            combined[:used] = ref["adaln_indices"]
            rope = build_padded_rope(ref, used, padded)
            bounds = (
                (0, used, padded)
                if args.host_bounds
                else torch.tensor((0, used, padded), dtype=torch.int32)
            )
            t0 = time.time()
            K.run_minimax_h3_dit_block(
                x, adaln_input(adaln[0]), combined,
                block["norm1_weight"], block["norm2_weight"], block["qkv_weight"],
                block["q_norm_weight"], block["k_norm_weight"], block["out_weight"],
                block["fc1_weight"], block["fc2_weight"],
                qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
                out_scale=block["out_scale"], out_scale2=block["out_scale2"],
                fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
                fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
                cu_seqlens=bounds, rope_cache=rope,
                adaln_params=params, core_num=args.core_num,
                **lora,
            )
            print(f"[lora-compile] size {size} padded={padded} {time.time() - t0:.1f}s", flush=True)
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session

    manifest = {
        "mode": "no-LoRA baseline" if args.base else f"R_max={lora_rank} LoRA branch, one block per padded tier",
        "pack": args.pack,
        "pack_sha256": __import__("hashlib").sha256(Path(args.pack).read_bytes()).hexdigest(),
        "models": compiled,
    }
    (out / "manifest_lora.json").write_text(json.dumps(manifest, indent=1))
    print("COMPILED_LORA", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
