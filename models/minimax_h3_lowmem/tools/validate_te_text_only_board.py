#!/usr/bin/env python3
"""Replay a recorded text-only (t2va) TE fixture on a board; never compile on a cache miss.

The t2va path skips the vision tower entirely (encode_ids with both vision
inputs None), so the fixture needs no ViT tensors — only the token ids and the
GPU reference hidden states:

    <reference>/te_input_ids.pt  {"input_ids": [S] long}   (ComfyUI h3_board_dump te_llm_in.pt)
    <reference>/te_out.pt        {"cond": [S, 5120]}       (ComfyUI h3_board_dump te_out.pt)

Produce the fixture by running a t2va workflow in ComfyUI on the GPU host with
the h3_board_dump custom node active, then copy te_llm_in.pt -> te_input_ids.pt
and te_out.pt unchanged into one reference directory.

Acceptance: hidden cos vs the GPU FP32 reference >= 0.9595 (the historical GPU
acceptance threshold the image-presentation fixture validated against); warm
median over --samples replays. The kernel shape set is the image path's (fixed
256-token chunks, position ids padded to [3, 256]), so this replays without any
new precompiled cache entries.
"""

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
    parser.add_argument("reference", type=Path, help="directory containing te_{input_ids,out}.pt")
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
        # The encoder wrapper also requests a session. AXCL engine init is
        # refcounted; this standalone process already owns it.
        with patch.object(ax, "init_session", lambda: None):
            replay(args)
    finally:
        import gc

        gc.collect()
        torch.axera.empty_cache()
        ax.finalize()


def replay(args):
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl_axera.text_encoder import (
        MiniMaxH3Qwen3VLTextAxera,
    )

    def load(name):
        return torch.load(args.reference / f"te_{name}.pt", map_location="cpu", weights_only=True)

    ids = load("input_ids")["input_ids"].reshape(-1)
    if bool((ids == 151655).any()):
        raise ValueError("text-only fixture carries image tokens; use validate_te_prefill_board.py")
    encoder = MiniMaxH3Qwen3VLTextAxera(os.environ["SGLANG_AXERA_H3_TE_CKPT"])
    encoder.warmup()

    def encode():
        torch.axera.synchronize()
        start = time.perf_counter()
        hidden = encoder.encode_ids(ids)
        torch.axera.synchronize()
        return hidden.cpu(), time.perf_counter() - start

    first, cold = encode()
    golden = load("out")["cond"].float().reshape_as(first)

    def gpu_cosine(value):
        """Use the FP32 reduction from the historical GPU acceptance report."""
        return torch.nn.functional.cosine_similarity(value.float().flatten(), golden.flatten(), dim=0).item()

    cosine = [gpu_cosine(first)]
    elapsed = []
    for _ in range(args.samples):
        output, seconds = encode()
        cosine.append(gpu_cosine(output))
        elapsed.append(seconds)
    print(
        json.dumps(
            dict(
                tokens=ids.numel(),
                hidden_cos=cosine[0],
                warm_cos=[round(c, 5) for c in cosine[1:]],
                warm_median_s=median(elapsed),
                cold_s=cold,
            )
        ),
        flush=True,
    )
    assert min(cosine) >= 0.9595


if __name__ == "__main__":
    main()
