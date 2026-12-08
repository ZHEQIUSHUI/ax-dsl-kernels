"""Compile the 1024² image kernels to board AXModels without an AXCL board.

The DSL compile API traces the same launch wrappers used by CRUN.  BRUN
execution is stubbed out so no board/session is opened; every distinct kernel
shape is exported into ``board_pkg/axmodels`` and recorded in a manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block, load_shared


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "board_pkg" / "axmodels"))
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--skip-vae", action="store_true")
    args = parser.parse_args()
    image_tokens = (args.size // 32) ** 2
    used = 51 + image_tokens
    padded = max((used + 63) // 64 * 64, (used + 255) // 256 * 256)
    refiner_size = max((51 + 63) // 64 * 64, 64)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K
    from sgl_kernel_axera.minimax_h3_image import kernels as KI

    ax.init(chip_num=1, core_num=args.core_num)
    builders = [
        value
        for module in (K, KI)
        for value in vars(module).values()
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
    original_image_session = KI.ensure_brun_session
    K.ensure_brun_session = lambda: None
    KI.ensure_brun_session = lambda: None
    compiled: list[dict] = []
    seen: set[str] = set()

    def compile_only(self, *launch_args, **launch_kwargs):
        # Resolve the content-addressed cache key *before* compiling.  The VAE
        # runner calls the same shape-specialised attention/FFN kernel once per
        # block; the first 24-layer attempt wasted several minutes recompiling
        # identical shapes because the dedup check lived after self.compile().
        self.process_io(*launch_args, **launch_kwargs)
        self._initialize_cache_metadata(using_compile_api=True)
        # compile() sets this before gen_cache_key(); mirror it or the precheck
        # hashes to a different key than the artifact on disk.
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
            print(f"[compile] reuse existing {self.func.__name__} {key[:12]}", flush=True)
        else:
            # process_io() above registered this launch in the chip context.
            # compile() calls it once more, so drop only the I/O registries it
            # populated while keeping the parsed AST/cache metadata.
            chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[compile] {self.func.__name__} -> {path.name} {path.stat().st_size} B", flush=True)
        if key in seen:
            return None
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

    KernelBuilder.__call__ = compile_only
    try:
        ref = torch.load(ROOT / "ref" / f"{args.size}_block0.pt", map_location="cpu", weights_only=False)
        emb = torch.load(ROOT / "ref" / f"{args.size}_embedding.pt", map_location="cpu", weights_only=True)
        final_path = ROOT / "ref" / f"{args.size}_final.pt"
        if final_path.exists():
            final = torch.load(final_path, map_location="cpu", weights_only=True)
        else:
            # Compilation depends on the final-layer tensor shapes, not values.
            # Reuse the real block-0 hidden state when the final capture is not
            # written yet; the numeric final-layer check still uses the real
            # capture once available.
            final = {
                "x": ref["x"],
                "timestep_indices": torch.zeros(used, dtype=torch.int64),
            }
        refiner = torch.load(ROOT / "ref" / f"{args.size}_refiner.pt", map_location="cpu", weights_only=True)
        shared = load_shared()
        adaln = load_adaln()

        t0 = time.time()
        KI.run_minimax_h3_image_embedding(
            emb["image_input"].to(torch.bfloat16),
            emb["text_input"].to(torch.bfloat16),
            shared["proj_in.weight"].to(torch.bfloat16),
            shared["proj_in.bias"].to(torch.bfloat16),
            shared["context.weight"].to(torch.bfloat16),
            shared["context.bias"].to(torch.bfloat16),
            video_source_indices=torch.arange(image_tokens, dtype=torch.int32),
            video_destination_indices=torch.arange(51, used, dtype=torch.int64),
            text_source_indices=torch.arange(51, dtype=torch.int32),
            text_destination_indices=torch.arange(51, dtype=torch.int64),
            token_count=padded,
            core_num=args.core_num,
        )

        ref_x = torch.zeros((refiner_size, 5376), dtype=torch.bfloat16)
        ref_x[:51] = refiner["input"].to(torch.bfloat16)
        stack = [
            tuple(
                shared[f"refiner.{i}.{name}"].to(torch.bfloat16)
                for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2")
            )
            for i in range(2)
        ]
        # Both refiner layers launch the same shape-specialised kernel.  Compile
        # one instance plus the boundary RMSNorm; the runtime still calls the
        # two-layer stack wrapper.
        K.run_minimax_h3_token_refiner(
            ref_x, *stack[0], cu_seqlens=(0, 51, refiner_size), core_num=args.core_num,
        )
        K.run_minimax_h3_rmsnorm(
            ref_x, shared["refiner.final_norm"].to(torch.bfloat16), core_num=args.core_num,
        )

        block = block_runtime_args(load_block(0))
        x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        x[:used] = ref["x"][0].to(torch.bfloat16)
        combined = torch.zeros(padded, dtype=torch.int64)
        combined[:used] = ref["adaln_indices"]
        rope = build_padded_rope(ref, used, padded)
        params = tuple(
            value.detach().to(torch.bfloat16).contiguous()
            for value in adaln[0]["blocks"][0]
        )
        K.run_minimax_h3_dit_block(
            x, adaln_input(adaln[0]), combined,
            block["norm1_weight"], block["norm2_weight"], block["qkv_weight"],
            block["q_norm_weight"], block["k_norm_weight"], block["out_weight"],
            block["fc1_weight"], block["fc2_weight"],
            qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
            out_scale=block["out_scale"], out_scale2=block["out_scale2"],
            fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
            fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
            cu_seqlens=(0, used, padded), rope_cache=rope,
            adaln_params=params, core_num=args.core_num,
        )

        fx = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        fx[:used] = final["x"][0].to(torch.bfloat16)
        inverse = torch.zeros(padded, dtype=torch.int64)
        inverse[:used] = final["timestep_indices"].to(torch.int64)
        shift, scale = adaln[0]["final"]
        KI.run_minimax_h3_image_final_layer(
            fx, inverse, shared["final.norm"].to(torch.bfloat16),
            shared["pdd.0.weight"].to(torch.bfloat16), shared["pdd.0.bias"].to(torch.bfloat16),
            adaln_input=adaln_input(adaln[0]), adaln_params=(shift, scale), core_num=args.core_num,
        )
        print(f"[compile] DiT kernels {time.time() - t0:.1f}s", flush=True)

        if not args.skip_vae:
            from axnn.dsl.kernels.minimax_h3_image_vae import runner as vae_runner
            for value in vars(vae_runner).values():
                if isinstance(value, KernelBuilder):
                    value.run_mode = ax.RunMode.BRUN
                    value.enable_cache = True
                    value.cache_path = out
                    value.dump_path = out.parent / "compile_dumps" / value.func.__name__
                    value.dump_path.mkdir(parents=True, exist_ok=True)
            state = load_file("/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers/diffusion_pytorch_model.safetensors")
            vae = vae_runner.MiniMaxH3ImageVAERunner(state)
            tile = torch.load(ROOT / "ref" / "vae_stages_1024.pt", map_location="cpu", weights_only=True)["latents"]
            row_batch = 5 if args.size == 1024 else 11
            for batch in (1, row_batch):
                vae.decode(
                    tile.to(torch.bfloat16).repeat(batch, 1, 1, 1),
                    core_count=args.core_num,
                )
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session
        KI.ensure_brun_session = original_image_session

    manifest = {
        "mode": "BRUN compile-only, no board session",
        "sequence": {
            "size": args.size,
            "used": used,
            "padded": padded,
            "tile_tokens": 256 + 5,
            "vae_row_batch": 5 if args.size == 1024 else 11,
        },
        "models": compiled,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("COMPILED", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
