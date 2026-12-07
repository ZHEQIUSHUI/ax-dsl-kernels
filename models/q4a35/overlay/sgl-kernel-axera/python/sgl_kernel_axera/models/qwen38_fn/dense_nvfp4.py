"""Compile-time selection of dense NVFP4 and MXFP8 runtime banks.

The routed experts are always NVFP4.  Dense projections were historically
BF16, so a kernel must only declare the extra scale-bank arguments when its
caller is built against a GGUF where that tensor group is quantized.  The
default is the existing BF16 contract.

``Q38_DENSE_NVFP4=1`` enables every group.  A comma-separated
``Q38_DENSE_NVFP4_GROUPS`` enables a subset: ``gdn,qsa,hc,ple,shared,lm_head``.
``Q38_DENSE_FP8_GROUPS`` selects MXFP8 (E4M3 + one E8M0 scale per 32 inputs)
for a disjoint subset.  FP8 groups expose only ``*_scale``; NVFP4 groups keep
both ``*_scale`` and ``*_scale2``.
"""

from __future__ import annotations

import os

ALL_GROUPS = ("gdn", "qsa", "hc", "ple", "shared", "lm_head")

HC_ATTN_SCALE_NAMES = (
    "hc_attn_down_scale", "hc_attn_down_scale2",
    "hc_attn_up_scale", "hc_attn_up_scale2",
)
HC_FFN_SCALE_NAMES = (
    "hc_ffn_down_scale", "hc_ffn_down_scale2",
    "hc_ffn_up_scale", "hc_ffn_up_scale2",
)
HC_SCALE_NAMES = HC_ATTN_SCALE_NAMES + HC_FFN_SCALE_NAMES
HEAD_SCALE_NAMES = (
    "final_hc_down_scale", "final_hc_down_scale2",
    "final_hc_up_scale", "final_hc_up_scale2",
    "lm_head_scale", "lm_head_scale2",
)
GDN_SCALE_NAMES = tuple(
    f"gdn_w_{name}_{suffix}"
    for name in ("q", "k", "v", "z", "o")
    for suffix in ("scale", "scale2")
)
QSA_SCALE_NAMES = tuple(
    f"qsa_w_{name}_{suffix}"
    for name in ("q", "k", "v", "o")
    for suffix in ("scale", "scale2")
) + (
    "qsa_w_index_qk_scale", "qsa_w_index_q_scale2",
    "qsa_w_index_k_scale2",
)
PLE_SCALE_NAMES = (
    "ple_key_scale", "ple_key_scale2", "ple_value_scale", "ple_value_scale2",
)
SHARED_SCALE_NAMES = tuple(
    f"moe_shared_{name}_proj_{suffix}"
    for name in ("gate", "up", "down")
    for suffix in ("scale", "scale2")
)


def _groups_from_env(flag: str, variable: str) -> frozenset[str]:
    if os.environ.get(flag, "0") == "1":
        return frozenset(ALL_GROUPS)
    raw = os.environ.get(variable, "")
    groups = frozenset(item.strip() for item in raw.split(",") if item.strip())
    unknown = groups.difference(ALL_GROUPS)
    if unknown:
        raise ValueError(f"unknown {variable}: {sorted(unknown)}")
    return groups


NVFP4_GROUPS = _groups_from_env("Q38_DENSE_NVFP4", "Q38_DENSE_NVFP4_GROUPS")
FP8_GROUPS = _groups_from_env("Q38_DENSE_FP8", "Q38_DENSE_FP8_GROUPS")
_OVERLAP = NVFP4_GROUPS.intersection(FP8_GROUPS)
if _OVERLAP:
    raise ValueError(
        "dense groups cannot be both NVFP4 and FP8: " + ",".join(sorted(_OVERLAP))
    )
ENABLED = NVFP4_GROUPS.union(FP8_GROUPS)


def enabled_groups() -> frozenset[str]:
    return ENABLED


def enabled(group: str) -> bool:
    return group in ENABLED


def nvfp4_enabled(group: str) -> bool:
    return group in NVFP4_GROUPS


def fp8_enabled(group: str) -> bool:
    return group in FP8_GROUPS


def names(group: str, values: tuple[str, ...]) -> tuple[str, ...]:
    if not enabled(group):
        return ()
    if fp8_enabled(group):
        return tuple(value for value in values if not value.endswith("_scale2"))
    return values


__all__ = [
    "ALL_GROUPS", "ENABLED", "FP8_GROUPS", "GDN_SCALE_NAMES", "HC_ATTN_SCALE_NAMES",
    "HC_FFN_SCALE_NAMES", "HC_SCALE_NAMES", "HEAD_SCALE_NAMES",
    "NVFP4_GROUPS", "PLE_SCALE_NAMES", "QSA_SCALE_NAMES", "SHARED_SCALE_NAMES",
    "enabled", "enabled_groups", "fp8_enabled", "names", "nvfp4_enabled",
]
