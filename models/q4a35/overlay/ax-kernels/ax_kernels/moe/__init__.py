# Minimal package initializer for vendored upstream MoE kernels
# Source: npu-codebase origin/feat/qwen38-qsa-phase1 @ a5069453b7
from .m_qwen3 import moe_experts

__all__ = ["moe_experts"]
