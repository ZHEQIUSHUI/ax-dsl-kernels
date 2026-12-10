"""Cache-only AX8860 replay against independent Torch SDPA on identical hidden rows."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import torch


def manifest(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.glob("*.axmodel"))}


def replay(args):
    from sgl_kernel_axera.minimax_h3 import kernels, te_refiner
    from token_refiner_torch import TokenRefinerTorch

    cache = args.cache.resolve()
    before = manifest(cache)
    if len(before) != 5:
        raise ValueError("expected an isolated five-model host cache")
    for builder in (
        te_refiner.minimax_h3_te_cond_proj_kernel,
        te_refiner.minimax_h3_refiner_attention,
        te_refiner.minimax_h3_refiner_qkv,
        te_refiner.minimax_h3_refiner_mlp,
        kernels.minimax_h3_rmsnorm_kernel,
    ):
        builder.cache_path = cache
    fixture = torch.load(args.hidden, map_location="cpu", weights_only=True)["cond"].reshape(-1, 5120)
    reference = None if args.skip_torch_reference else TokenRefinerTorch(str(args.shared_pt))
    weights = te_refiner.load_te_refiner_weights(str(args.shared_pt))

    def measure(call):
        torch.axera.synchronize()
        start = time.perf_counter()
        result = call()
        torch.axera.synchronize()
        return result, time.perf_counter() - start

    for length in args.lengths:
        rows = fixture.repeat((length + len(fixture) - 1) // len(fixture), 1)[:length].bfloat16()
        device_rows = rows.to("axera")
        run = lambda: te_refiner.run_te_refiner_dsl(device_rows, weights)
        result, first = measure(run)
        samples = []
        for _ in range(args.samples):
            result, seconds = measure(run)
            samples.append(seconds)
        got = result.cpu().float()
        metrics = {}
        if reference is not None:
            expected = reference(rows).float()
            cosine = torch.nn.functional.cosine_similarity(got, expected, dim=-1)
            relative = float((got - expected).norm() / expected.norm())
            metrics = dict(
                mean_cos=float(cosine.mean()),
                min_cos=float(cosine.min()),
                rel_l2=relative,
            )
        print(
            json.dumps(
                dict(
                    rows=length,
                    first_s=first,
                    warm_s=median(samples),
                    samples=samples,
                    **metrics,
                )
            ),
            flush=True,
        )
        assert got.shape == (length, 5376) and torch.isfinite(got).all()
        if reference is not None:
            assert float(cosine.mean()) >= 0.999 and float(cosine.min()) >= 0.995 and relative < 0.03
        if args.gpu_context and length == len(fixture):
            import numpy as np

            golden = torch.from_numpy(np.load(args.gpu_context)).float().reshape_as(got)
            gpu_cosine = torch.nn.functional.cosine_similarity(got, golden, dim=-1)
            print(
                json.dumps(
                    dict(
                        gpu_rows=length,
                        mean_cos=float(gpu_cosine.mean()),
                        min_cos=float(gpu_cosine.min()),
                        rel_l2=float((got - golden).norm() / golden.norm()),
                    )
                ),
                flush=True,
            )
            assert float(gpu_cosine.mean()) >= 0.999
        if args.legacy_cache and length == 1938:

            def old():
                hidden = te_refiner.run_te_cond_proj(device_rows, weights["cond_weight"], weights["cond_bias"])
                return kernels.run_minimax_h3_token_refiner_stack(
                    hidden, weights["blocks"], weights["final_norm"], cu_seqlens=[0, length]
                )

            with (
                patch.object(te_refiner.minimax_h3_te_cond_proj_kernel, "cache_path", args.legacy_cache),
                patch.object(kernels.minimax_h3_token_refiner_kernel, "cache_path", args.legacy_cache),
                patch.object(kernels.minimax_h3_rmsnorm_kernel, "cache_path", args.legacy_cache),
            ):
                measure(old)
                times = []
                for _ in range(args.samples):
                    previous, seconds = measure(old)
                    times.append(seconds)
                paired = torch.nn.functional.cosine_similarity(got, previous.cpu().float(), dim=-1)
                print(
                    json.dumps(
                        dict(
                            legacy_rows=length,
                            warm_s=median(times),
                            samples=times,
                            new_vs_old_mean_cos=float(paired.mean()),
                        )
                    ),
                    flush=True,
                )
                assert float(paired.mean()) >= 0.999
    assert manifest(cache) == before
    print("PASS: cache unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shared_pt", "hidden", "cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 513, 1935, 1938, 2355, 2560, 1])
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--legacy-cache", type=Path)
    parser.add_argument(
        "--skip-torch-reference",
        action="store_true",
        help="avoid the slow full-sequence Torch reference on the board",
    )
    parser.add_argument("--gpu-context", type=Path, help="matching GPU step0_packed context.npy")
    args = parser.parse_args()
    if os.environ.get("RUN_MODE") != "BRUN" or os.environ.get("H3_ALLOW_BOARD_COMPILE") != "0":
        parser.error("set RUN_MODE=BRUN H3_ALLOW_BOARD_COMPILE=0")
    import torch_axera  # noqa: F401
    import axnn.dsl as ax
    from sgl_kernel_axera.runtime import forbid_board_compile

    forbid_board_compile()
    ax.init_session()
    try:
        with patch.object(ax, "init_session", lambda: None):
            replay(args)
    finally:
        gc.collect()
        torch.axera.empty_cache()
        ax.finalize()


if __name__ == "__main__":
    main()
