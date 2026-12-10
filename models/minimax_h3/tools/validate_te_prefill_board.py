"""Replay the recorded GPU TE fixture on a board; never compile on a cache miss."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="directory containing te_{input_ids,vit_in,vit_out,out}.pt")
    parser.add_argument(
        "--phase1-ab", action="store_true", help="also replay host-precompiled compact page-table fixtures"
    )
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if os.environ.get("RUN_MODE") != "BRUN" or os.environ.get("H3_ALLOW_BOARD_COMPILE") == "1":
        parser.error("requires BRUN with board compilation forbidden")
    if args.samples < 1:
        parser.error("--samples must be positive")

    import torch_axera  # noqa: F401
    from sgl_kernel_axera.runtime import forbid_board_compile

    forbid_board_compile()
    import axnn.dsl as ax

    ax.init_session()
    try:
        # The encoder and residual wrappers also request a session. AXCL
        # engine init is refcounted; this standalone process already owns it.
        with patch.object(ax, "init_session", lambda: None):
            replay(args)
    finally:
        import gc

        gc.collect()
        torch.axera.empty_cache()
        ax.finalize()


def replay(args):
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl_axera import h3_text_llm
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl_axera.text_encoder import (
        MiniMaxH3Qwen3VLTextAxera,
    )

    def load(name):
        return torch.load(args.reference / f"te_{name}.pt", map_location="cpu", weights_only=True)

    ids = load("input_ids")["input_ids"]
    vision = load("vit_in")
    pixels, grid = vision["image"], vision["grid"]
    encoder = MiniMaxH3Qwen3VLTextAxera(os.environ["SGLANG_AXERA_H3_TE_CKPT"])
    encoder.warmup()
    fixed = h3_text_llm.prefill_chunk_metadata

    def specialized(positions, page_index, indices):
        return fixed(positions, page_index, indices[: max(page_index, 1)])

    def encode(metadata, tokens):
        with patch.object(h3_text_llm, "prefill_chunk_metadata", metadata):
            torch.axera.synchronize()
            start = time.perf_counter()
            hidden = encoder.encode_ids(tokens, pixel_values=pixels, image_grid_thw=grid)
            torch.axera.synchronize()
            elapsed = time.perf_counter() - start
        return hidden.cpu(), elapsed

    first, cold = encode(fixed, ids)
    golden = load("out")["cond"].float().reshape_as(first)

    def gpu_cosine(value):
        """Use the FP32 reduction from the historical GPU acceptance report."""
        return torch.nn.functional.cosine_similarity(value.float().flatten(), golden.flatten(), dim=0).item()

    similarity = gpu_cosine(first)
    merger, _ = encoder._vit.encode(pixels.bfloat16()[None].contiguous().to("axera"))
    ref_merger = load("vit_out")["merged"].float()
    merger_error = ((merger.cpu().float().reshape_as(ref_merger) - ref_merger).norm() / ref_merger.norm()).item()
    print(json.dumps(dict(tokens=ids.numel(), hidden_cos=similarity, merger_rel=merger_error, cold_s=cold)), flush=True)
    assert similarity >= 0.9595 and merger_error < 0.08

    variants = {"fixed": fixed}
    if args.phase1_ab:
        variants["phase1"] = specialized
        encode(specialized, ids)
    samples = {name: [] for name in variants}
    cosine = {name: [] for name in variants}
    for index in range(args.samples):
        for name in list(variants) if index % 2 == 0 else list(reversed(variants)):
            output, elapsed = encode(variants[name], ids)
            cosine[name].append(gpu_cosine(output))
            samples[name].append(elapsed)
    delta = median(samples["fixed"]) / median(samples["phase1"]) - 1 if args.phase1_ab else None
    print(
        json.dumps(
            dict(samples_s=samples, median_s={k: median(v) for k, v in samples.items()}, gpu_cos=cosine, delta=delta)
        ),
        flush=True,
    )
    assert all(median(values) >= 0.9595 for values in cosine.values())
    if ids.numel() < 8192:
        extra = ids.reshape(-1)[-1:].expand(8192 - ids.numel())
        longest, elapsed = encode(fixed, torch.cat((ids.reshape(-1), extra)))
        assert longest.shape == (8192, first.shape[-1]) and torch.isfinite(longest).all()
        prefix_cos = gpu_cosine(longest[: ids.numel()])
        print(json.dumps(dict(tokens=8192, prefix_gpu_cos=prefix_cos, elapsed_s=elapsed)), flush=True)
        assert prefix_cos >= 0.9595
    if delta is not None and delta > 0.02:
        raise RuntimeError(f"TE regression {delta:.2%} exceeds 2%")


if __name__ == "__main__":
    main()
