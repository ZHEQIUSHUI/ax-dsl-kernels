"""Build Wave 1 direct-port 125B Wenhao Prefill kernels (embed, ple, gdn, head, moe_gdn, moe_qsa)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from w1_common import KERNELS_DIR, compile_and_save, make_nvfp4, setup_overlay

# 125B-A6B model geometry constants (matching shipping dense.bin / bind.json)
VOCAB = 248320
MAX_ID = 248319
H = 2560
BRANCHES = 4
RANK = 320
E = 512
TOP_K = 10
INTER = 640
GDN_KH = 16
GDN_VH = 48
GDN_DIM = 128


def build_embed() -> dict:
    import torch
    from ax_kernels.models.qwen4.prefill import embedding_prefill

    rows = 4096
    kwargs = dict(
        token_ids=torch.empty((rows,), dtype=torch.int32),
        weight=torch.empty((VOCAB, H), dtype=torch.bfloat16),
        output=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
        qo_indptr=torch.empty((2,), dtype=torch.int32),
    )
    return compile_and_save(
        embedding_prefill,
        KERNELS_DIR / "embed.axmodel",
        kwargs,
        bind_role="embed",
    )


def build_ple() -> dict:
    import torch
    from ax_kernels.models.qwen4.ple import ngram_ple_prefill

    rows = 4096
    kwargs = dict(
        residual=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
        embedding=torch.empty((rows, H), dtype=torch.bfloat16),
        conv_state=torch.empty((9, BRANCHES, H), dtype=torch.bfloat16),
        key_weight=torch.empty((BRANCHES * H, H), dtype=torch.bfloat16),
        value_weight=torch.empty((H, H), dtype=torch.bfloat16),
        key_norm=torch.empty((BRANCHES, H), dtype=torch.float32),
        query_norm=torch.empty((BRANCHES, H), dtype=torch.float32),
        conv_norm=torch.empty((BRANCHES, H), dtype=torch.float32),
        conv_weight=torch.empty((BRANCHES, H, 4), dtype=torch.bfloat16),
        output=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
        qo_indptr=torch.empty((2,), dtype=torch.int32),
    )
    return compile_and_save(
        ngram_ple_prefill,
        KERNELS_DIR / "ple.axmodel",
        kwargs,
        bind_role="ple.4096",
    )


def build_gdn() -> dict:
    import torch
    from ax_kernels.models.qwen4.gdn import gdn_prefill

    rows = 4096
    k_w = GDN_KH * GDN_DIM  # 2048
    v_w = GDN_VH * GDN_DIM  # 6144
    kwargs = dict(
        x=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
        qo_indptr=torch.empty((2,), dtype=torch.int32),
        state_in=torch.empty((1, GDN_VH, GDN_DIM, GDN_DIM), dtype=torch.float32),
        q_conv_state_in=torch.empty((1, 3, k_w), dtype=torch.bfloat16),
        k_conv_state_in=torch.empty((1, 3, k_w), dtype=torch.bfloat16),
        v_conv_state_in=torch.empty((1, 3, v_w), dtype=torch.bfloat16),
        gr_norm=torch.empty((BRANCHES, H), dtype=torch.float32),
        gr_down=torch.empty((RANK, BRANCHES * H), dtype=torch.bfloat16),
        gr_up=torch.empty((BRANCHES * H, RANK), dtype=torch.bfloat16),
        gr_write=torch.empty((BRANCHES, BRANCHES * H), dtype=torch.bfloat16),
        w_q=make_nvfp4((k_w, H)),
        w_q_scale=torch.empty((k_w, H // 16), dtype=torch.float8_e4m3fn),
        w_q_scale2=torch.empty((1,), dtype=torch.float32),
        w_q_conv=torch.empty((k_w, 1, 4), dtype=torch.bfloat16),
        w_k=make_nvfp4((k_w, H)),
        w_k_scale=torch.empty((k_w, H // 16), dtype=torch.float8_e4m3fn),
        w_k_scale2=torch.empty((1,), dtype=torch.float32),
        w_k_conv=torch.empty((k_w, 1, 4), dtype=torch.bfloat16),
        w_v=make_nvfp4((v_w, H)),
        w_v_scale=torch.empty((v_w, H // 16), dtype=torch.float8_e4m3fn),
        w_v_scale2=torch.empty((1,), dtype=torch.float32),
        w_v_conv=torch.empty((v_w, 1, 4), dtype=torch.bfloat16),
        w_z=make_nvfp4((v_w, H)),
        w_z_scale=torch.empty((v_w, H // 16), dtype=torch.float8_e4m3fn),
        w_z_scale2=torch.empty((1,), dtype=torch.float32),
        w_a=make_nvfp4((GDN_VH, H)),
        w_a_scale=torch.empty((GDN_VH, H // 16), dtype=torch.float8_e4m3fn),
        w_a_scale2=torch.empty((1,), dtype=torch.float32),
        w_b=make_nvfp4((GDN_VH, H)),
        w_b_scale=torch.empty((GDN_VH, H // 16), dtype=torch.float8_e4m3fn),
        w_b_scale2=torch.empty((1,), dtype=torch.float32),
        a_log=torch.empty((GDN_VH,), dtype=torch.float32),
        dt_bias=torch.empty((GDN_VH,), dtype=torch.bfloat16),
        o_norm_w=torch.empty((GDN_DIM,), dtype=torch.bfloat16),
        w_o=make_nvfp4((H, v_w)),
        w_o_scale=torch.empty((H, v_w // 16), dtype=torch.float8_e4m3fn),
        w_o_scale2=torch.empty((1,), dtype=torch.float32),
        output=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
    )
    return compile_and_save(
        gdn_prefill,
        KERNELS_DIR / "gdn.axmodel",
        kwargs,
        bind_role="gdn",
    )


def build_head() -> dict:
    import torch
    from head_125b import head_125b

    kwargs = dict(
        residual=torch.empty((1, BRANCHES, H), dtype=torch.bfloat16),
        scratch=torch.empty((8, H), dtype=torch.bfloat16),
        norm=torch.empty((H,), dtype=torch.float32),
        weights=make_nvfp4((VOCAB, H)),
        scale=torch.empty((VOCAB, H // 16), dtype=torch.float8_e4m3fn),
        scale2=torch.empty((1,), dtype=torch.float32),
        gr_norm=torch.empty((BRANCHES, H), dtype=torch.float32),
        gr_down=torch.empty((RANK, BRANCHES * H), dtype=torch.bfloat16),
        gr_up=torch.empty((BRANCHES * H, RANK), dtype=torch.bfloat16),
        logits=torch.empty((8, VOCAB), dtype=torch.float32),
        token=torch.empty((1,), dtype=torch.int32),
        max_id=MAX_ID,
    )
    return compile_and_save(
        head_125b,
        KERNELS_DIR / "head.axmodel",
        kwargs,
        bind_role="head",
    )


def build_moe(kind: str, rows: int) -> dict:
    import torch
    from ax_kernels.models.qwen4.moe import moe_prefill

    assert kind in ("moe_gdn", "moe_qsa")
    assert rows in (256, 512, 1024, 2048, 4096)
    chunk_size = 88 if rows == 4096 else 64
    is_gdn = kind == "moe_gdn"

    kwargs = dict(
        residual=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
        gr_norm=torch.empty((BRANCHES, H), dtype=torch.float32),
        gr_down=torch.empty((RANK, BRANCHES * H), dtype=torch.bfloat16),
        gr_up=torch.empty((BRANCHES * H, RANK), dtype=torch.bfloat16),
        gr_write=torch.empty((BRANCHES, BRANCHES * H), dtype=torch.bfloat16),
        w_route=torch.empty((E, H), dtype=torch.bfloat16),
        w_scale_route=torch.empty((E, 1), dtype=torch.float32),
        w_scale2_route=torch.empty((1,), dtype=torch.float32),
        w_gate=make_nvfp4((E, 2 * INTER, H)),
        w_scale_gate=torch.empty((E, 2 * INTER, H // 16), dtype=torch.float8_e4m3fn),
        w_scale2_gate=torch.empty((E, 2), dtype=torch.float32),
        w_down=make_nvfp4((E, H, INTER)),
        w_scale_down=torch.empty((E, H, INTER // 16), dtype=torch.float8_e4m3fn),
        w_scale2_down=torch.empty((E,), dtype=torch.float32),
        shared_expert_gate=torch.empty((H, 1), dtype=torch.bfloat16),
        gr_mixed=torch.empty((rows, H), dtype=torch.bfloat16),
        gr_injection=torch.empty((rows, BRANCHES), dtype=torch.bfloat16),
        gr_branch=torch.empty((rows, H), dtype=torch.bfloat16),
        output_ax=torch.empty((rows, BRANCHES, H), dtype=torch.bfloat16),
        top_k=TOP_K,
        num_experts=E,
        norm_topk_prob=True,
        chunk_size=chunk_size,
    )
    if is_gdn:
        kwargs.update(
            w_shared_expert_mlp_gate=make_nvfp4((INTER, H)),
            w_scale_shared_expert_mlp_gate=torch.empty((INTER, H // 16), dtype=torch.float8_e4m3fn),
            w_scale2_shared_expert_mlp_gate=torch.empty((1,), dtype=torch.float32),
            w_shared_expert_mlp_up=make_nvfp4((INTER, H)),
            w_scale_shared_expert_mlp_up=torch.empty((INTER, H // 16), dtype=torch.float8_e4m3fn),
            w_scale2_shared_expert_mlp_up=torch.empty((1,), dtype=torch.float32),
            w_shared_expert_mlp_down=make_nvfp4((H, INTER)),
            w_scale_shared_expert_mlp_down=torch.empty((H, INTER // 16), dtype=torch.float8_e4m3fn),
            w_scale2_shared_expert_mlp_down=torch.empty((1,), dtype=torch.float32),
        )
    else:
        kwargs.update(
            w_shared_expert_mlp_gate=torch.empty((INTER, H), dtype=torch.bfloat16),
            w_shared_expert_mlp_up=torch.empty((INTER, H), dtype=torch.bfloat16),
            w_shared_expert_mlp_down=torch.empty((H, INTER), dtype=torch.bfloat16),
        )

    fname = f"{kind}.axmodel" if rows == 4096 else f"r{rows}.{kind}.axmodel"
    bind_role = kind if rows == 4096 else f"r{rows}.{kind}"
    return compile_and_save(
        moe_prefill,
        KERNELS_DIR / fname,
        kwargs,
        bind_role=bind_role,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        required=True,
        choices=["embed", "ple", "gdn", "head", "moe_gdn", "moe_qsa"],
    )
    parser.add_argument("--rows", type=int, default=4096)
    args = parser.parse_args()

    setup_overlay(use_local_overlay=True)
    if args.target == "embed":
        info = build_embed()
    elif args.target == "ple":
        info = build_ple()
    elif args.target == "gdn":
        info = build_gdn()
    elif args.target == "head":
        info = build_head()
    else:
        info = build_moe(args.target, args.rows)

    abi = info.get("abi_check", {})
    print(
        f"[DONE] {info['name']}: size={info['file_bytes']}B, time={info['compile_sec']}s, "
        f"swaps={info['swaps']}, barrier={'PASS' if info['barrier_pass'] else 'FAIL'}, "
        f"abi={'OK' if abi.get('ok') else 'MISMATCH'} "
        f"({abi.get('matched_weights')}/{abi.get('total_bind_weights')}) "
        f"src={info['source_file']}",
        flush=True,
    )
    if not info["barrier_pass"]:
        print("  BARRIER FAIL:", json.dumps(info["barrier_summary"]), flush=True)
        sys.exit(2)
    if abi and not abi.get("ok"):
        print("  ABI MISMATCH:", abi["mismatches"], flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
