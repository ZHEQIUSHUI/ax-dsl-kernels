# Minimal re-export of rmsnorm for vendored upstream ax_kernels.moe.m_qwen3
# Source: npu-codebase origin/feat/qwen38-qsa-phase1 @ a5069453b7
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm

__all__ = ["rmsnorm"]
