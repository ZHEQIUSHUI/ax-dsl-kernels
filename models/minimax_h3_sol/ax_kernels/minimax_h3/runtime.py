"""Runtime helpers for the ported MiniMax-H3 kernel wrappers."""

import os

import axnn.dsl as ax


def ensure_brun_session():
    """Initialize the AXCL session once when kernels execute in BRUN mode."""
    run_mode = ax.RunMode(os.environ.get("RUN_MODE", "CRUN"))
    if run_mode is ax.RunMode.BRUN:
        ax.init_session()
