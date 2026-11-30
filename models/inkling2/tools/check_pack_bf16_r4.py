#!/usr/bin/env python3
"""Offline check for the R4 BF16 misc pack: exact values and stream size."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "kernels")]

from inkling2_gguf_torch import GGUFWeights  # noqa: E402
import inkling2_packs as packs_mod  # noqa: E402
from inkling2_packs import BF16_MISC, build_packs  # noqa: E402
from crun_inkling2_full_decode import build_weights  # noqa: E402


def main():
    g = GGUFWeights()
    packs = build_packs(g)
    print("packs", {k: int(v.numel() * v.element_size()) for k, v in packs.items()}, flush=True)
    for u in (0, 5, 6, 18, 23):
        ref = build_weights(g, u)
        for key in BF16_MISC:
            if key not in ref:
                continue
            pack, off, shape, _ = packs_mod.LAYOUT[u][key]
            assert pack == "misc_bf16", (u, key, pack)
            n = 1
            for d in shape:
                n *= d
            a, b = packs[pack][off:off + n].reshape(*shape), ref[key].bfloat16()
            assert a.dtype == torch.bfloat16 and a.shape == b.shape, (u, key, a.shape, b.shape)
            assert torch.equal(a, b), (u, key, (a.float() - b.float()).abs().max())
        for key in ("attn_norm_w", "ffn_norm_w", "rel_scale", "q_scale"):
            if key in ref:
                pack, off, shape, _ = packs_mod.LAYOUT[u][key]
                n = 1
                for d in shape:
                    n *= d
                assert torch.equal(packs[pack][off:off + n].reshape(*shape), ref[key]), (u, key)
        print(f"layer {u}: bf16 misc exactly equals runtime-cast reference", flush=True)
    old = 211398624
    new = int(packs["misc"].numel() * packs["misc"].element_size()) + int(
        packs["misc_bf16"].numel() * packs["misc_bf16"].element_size())
    apps = list(range(24)) + list(range(6, 18)) * 2
    old_members = {m["name"]: int(m["bytes"]) for m in packs_mod.MEMBERS if m["pack"] == "misc"}
    weighted = 0
    for u in apps:
        for key, (pack, off, shape, _) in packs_mod.LAYOUT[u].items():
            if pack not in ("misc", "misc_bf16"):
                continue
            n = 1
            for d in shape:
                n *= d
            weighted += n * (2 if pack == "misc_bf16" else 4)
    print(f"one-copy misc {old/1e6:.3f} -> {new/1e6:.3f} MB; "
          f"48-application misc stream {weighted/1e6:.3f} MB", flush=True)


if __name__ == "__main__":
    main()
