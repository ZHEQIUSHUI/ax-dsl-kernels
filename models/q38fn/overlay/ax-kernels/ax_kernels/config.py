# Vendored from npu-codebase branch origin/feat/qwen38-qsa-phase1 @ a5069453b7
# Original path: ax-kernels/ax_kernels/config.py
"""Process-wide defaults for kernel execution and model launches."""

import os

import axnn.dsl as ax

RUN_MODE = ax.RunMode(os.environ.get("RUN_MODE", "BRUN"))
CORE_NUM = int(os.environ.get("SGLANG_AXERA_KERNEL_CORE_NUM", "4"))
GRID = CORE_NUM
