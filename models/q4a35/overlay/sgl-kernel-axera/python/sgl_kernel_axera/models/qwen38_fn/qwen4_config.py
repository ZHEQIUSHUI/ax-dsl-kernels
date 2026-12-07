"""Qwen4 text-model geometry shared by the layered kernels.

The Flash-Next configuration is the default so existing builds keep their
exact shapes.  Select the smaller Qwen4-35B-A3B model with
``Q4_CONFIG=35b_a3b`` (or ``qwen4_35b_a3b``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen4Config:
    name: str
    model_type: str
    hidden_size: int
    num_layers: int
    vocab_size: int
    hc_count: int
    hc_lowrank: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    indexer_n_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    partial_rotary_factor: float
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    split_ngram_parts: int
    max_position_embeddings: int
    mtp_num_hidden_layers: int
    ple_layer_ids: tuple[int, ...]
    bos_token_id: int
    eos_token_id: int
    image_token_id: int
    video_token_id: int

    @property
    def hc_width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def gdn_q_width(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_k_width(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_v_width(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_width(self) -> int:
        return self.gdn_q_width + self.gdn_k_width + self.gdn_v_width

    @property
    def qsa_q_width(self) -> int:
        # Qwen4 packs the output gate into ATTN_Q: [q | gate] per head.
        return 2 * self.num_attention_heads * self.head_dim

    @property
    def qsa_kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qsa_o_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def indexer_q_width(self) -> int:
        return self.indexer_n_heads * self.indexer_head_dim

    @property
    def indexer_qk_width(self) -> int:
        return (self.indexer_n_heads + 1) * self.indexer_head_dim

    @property
    def selected_slots(self) -> int:
        return self.indexer_budget + self.indexer_compress_ratio - 1

    @property
    def gdn_layers(self) -> int:
        return self.num_layers - self.num_layers // 4

    @property
    def qsa_layers(self) -> int:
        return self.num_layers // 4

    @property
    def ple_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_layer_id(self) -> int:
        return self.ple_layer_ids[0]

    @property
    def value_heads_per_key(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads

    @property
    def moe_route_width(self) -> int:
        return self.num_experts

    def validate(self) -> None:
        assert self.num_layers % 4 == 0
        assert self.hc_count > 1 and self.hc_lowrank > 0
        assert self.gdn_width % 4 == 0
        assert self.num_attention_heads % 4 == 0
        assert self.num_experts % 4 == 0
        assert self.moe_intermediate_size % 4 == 0
        assert self.indexer_budget % self.indexer_compress_ratio == 0
        assert self.linear_conv_kernel_dim == 4


FLASH_NEXT = Qwen4Config(
    name="flash_next",
    model_type="qwen4_exp_text",
    hidden_size=2560,
    num_layers=48,
    vocab_size=248320,
    hc_count=4,
    hc_lowrank=320,
    num_experts=512,
    num_experts_per_tok=10,
    moe_intermediate_size=640,
    shared_expert_intermediate_size=640,
    num_attention_heads=24,
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    indexer_n_heads=4,
    indexer_head_dim=128,
    indexer_budget=2048,
    indexer_compress_ratio=4,
    partial_rotary_factor=0.25,
    ngram_size=3,
    heads_per_ngram=8,
    ngram_vocab_size_base=20_000_000,
    make_ngram_vocab_size_divisible_by=128,
    split_ngram_parts=128,
    max_position_embeddings=262144,
    mtp_num_hidden_layers=1,
    ple_layer_ids=(1,),
    bos_token_id=248044,
    eos_token_id=248044,
    image_token_id=248056,
    video_token_id=248057,
)

QWEN4_35B_A3B = Qwen4Config(
    name="qwen4_35b_a3b",
    model_type="qwen4_moe_text",
    hidden_size=2048,
    num_layers=40,
    vocab_size=248320,
    hc_count=4,
    hc_lowrank=256,
    num_experts=256,
    num_experts_per_tok=8,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    indexer_n_heads=4,
    indexer_head_dim=128,
    indexer_budget=2048,
    indexer_compress_ratio=4,
    partial_rotary_factor=0.25,
    ngram_size=3,
    heads_per_ngram=8,
    ngram_vocab_size_base=10_000_000,
    make_ngram_vocab_size_divisible_by=512,
    split_ngram_parts=128,
    max_position_embeddings=1048576,
    mtp_num_hidden_layers=1,
    # HF ``ple_layer_ids`` is 1-based; physical layer 2 (1-based) -> index 1.
    ple_layer_ids=(1,),
    bos_token_id=248044,
    eos_token_id=248044,
    image_token_id=248056,
    video_token_id=248057,
)


_CONFIGS = {
    "flash_next": FLASH_NEXT,
    "qwen4_flash_next": FLASH_NEXT,
    "qwen4_exp": FLASH_NEXT,
    "35b_a3b": QWEN4_35B_A3B,
    "qwen4_35b_a3b": QWEN4_35B_A3B,
    "qwen4_moe": QWEN4_35B_A3B,
}


def select_config(name: str | None = None) -> Qwen4Config:
    key = (name or os.environ.get("Q4_CONFIG", "flash_next")).strip().lower()
    try:
        config = _CONFIGS[key]
    except KeyError as error:
        raise ValueError(
            f"unknown Q4_CONFIG {key!r}; choose from {sorted(_CONFIGS)}"
        ) from error
    config.validate()
    return config


ACTIVE = select_config()


__all__ = [
    "ACTIVE",
    "FLASH_NEXT",
    "QWEN4_35B_A3B",
    "Qwen4Config",
    "select_config",
]
