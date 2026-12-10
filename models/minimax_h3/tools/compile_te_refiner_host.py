"""Compile the five fixed-row refiner AXModels on the development host."""

import argparse
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("shared_pt", type=Path)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--audit-only", action="store_true", help="verify the native keys without compiling")
    args = parser.parse_args()
    if os.environ.get("RUN_MODE") != "BRUN" or os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
        parser.error("set RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 on the host")
    args.out.mkdir(parents=True, exist_ok=True)
    from axnn.dsl import ctx
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.cache import resolve_external_vars
    from compile_te_llm_host import compile_only_patches

    compile_only_patches()
    from sgl_kernel_axera.minimax_h3 import te_refiner

    if args.max_tokens is None:
        args.max_tokens = te_refiner.DEFAULT_MAX_TOKENS

    artifacts = set()

    def cache_path(builder, inputs):
        builder._initialize_cache_metadata()
        refs = resolve_external_vars(builder._cache_external_refs) if builder._cache_external_refs else None
        key, _ = builder._cache_key_generator.gen_cache_key(
            inputs,
            {},
            *builder._launch,
            ctx.configured_chip_num,
            ctx.configured_chip_id,
            os.getenv("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "1") == "1",
            builder._use_mlir,
            refs,
        )
        return Path(builder._cache_file_path(key))

    def compile_model(builder, *inputs):
        builder.cache_path = args.out
        path = cache_path(builder, inputs)
        if path in artifacts:
            return
        if args.audit_only:
            if builder is te_refiner.minimax_h3_refiner_attention:
                for length in range(1, args.max_tokens + 1):
                    tail = (length - 1) // te_refiner.QUERY_GROUP_TILE * te_refiner.QUERY_GROUP_TILE
                    controls = torch.tensor([length, tail], dtype=torch.int32)
                    assert cache_path(builder, (*inputs[:3], controls[:1], controls[1:], *inputs[5:])) == path
            elif builder is te_refiner.minimax_h3_refiner_qkv:
                for offset in range(0, args.max_tokens, te_refiner.QUERY_GROUP_TILE):
                    assert cache_path(builder, (*inputs[:-1], torch.tensor([offset], dtype=torch.uint32))) == path
        else:
            actual = Path(builder.compile(*inputs))
            if actual != path:
                raise RuntimeError(f"Compiler produced {actual}, expected {path}")
        if not path.is_file():
            raise RuntimeError(f"Missing host artifact: {path}")
        artifacts.add(path)
        print(path, flush=True)

    KernelBuilder.__call__ = compile_model
    weights = te_refiner.load_te_refiner_weights(str(args.shared_pt), "cpu")
    width = weights["cond_weight"].shape[1]
    te_refiner.run_te_refiner_dsl(torch.ones((1, width), dtype=torch.bfloat16), weights, max_tokens=args.max_tokens)
    if len(artifacts) != 5:
        raise RuntimeError(f"Expected five distinct artifacts, got {artifacts}")
    if args.audit_only:
        print(f"Audited {args.max_tokens} lengths: five production keys, five matching AXModels")


if __name__ == "__main__":
    main()
