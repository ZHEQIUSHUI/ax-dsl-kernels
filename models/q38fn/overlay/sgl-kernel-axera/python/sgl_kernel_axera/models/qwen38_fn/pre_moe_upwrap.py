"""Prefill MoE kernel wrapping upstream ax_kernels.moe.m_qwen3 with published Q4A35 ABI & HC write.

Replaces the external-worktree monkey-patch from build/r48/moe_upwrap.py with direct
in-tree imports of vendored ax_kernels.moe.m_qwen3 (origin/feat/qwen38-qsa-phase1 @ a5069453b7).
"""
from __future__ import annotations

import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.moe.m_qwen3 import moe_experts as upstream_moe_experts

from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

BRANCHES = ACTIVE.hc_count
HIDDEN = ACTIVE.hidden_size
MOE_TOP_K = ACTIVE.num_experts_per_tok
NUM_EXPERTS = ACTIVE.num_experts
HC_TILE = 64

# Exact alphabetical keyword-only weight names matching published pre_moe_2048.axmodel
WEIGHT_BANK_NAMES = [
    "hc_ffn_down",
    "hc_ffn_inject",
    "hc_ffn_norm",
    "hc_ffn_up",
    "moe_expert_down",
    "moe_expert_down_scale",
    "moe_expert_down_scale2",
    "moe_expert_gate_up",
    "moe_expert_gate_up_scale",
    "moe_expert_gate_up_scale2",
    "moe_route",
    "moe_route_scale",
    "moe_route_scale2",
    "moe_shared_down_proj",
    "moe_shared_down_proj_scale",
    "moe_shared_gate",
    "moe_shared_gate_proj",
    "moe_shared_gate_proj_scale",
    "moe_shared_up_proj",
    "moe_shared_up_proj_scale",
]


def _stage_scalar(value):
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _view(banks, bank, index):
    """Register a runtime bank-layer coordinate and return the 0-th template."""
    if isinstance(index, int):
        index = ax.dsl.full((1,), ax.int32, index)
    rows = bank.shape_size // bank.shape[0] // bank.shape[-1]
    banks[bank.name] = (bank, (index, rows, 0))
    return bank[0:1].reshape(*bank.shape[1:])


def _hc_write(residual, branch, injection, output):
    """Exact published hc_write: R + s[..., None] * y[:, None, :] in FP32."""
    rows, branches, hidden = residual.shape
    assert 1 <= rows <= 64
    assert branch.shape == (rows, hidden), (branch.shape, rows, hidden)
    assert injection.shape == (rows, branches)
    value = ax.dsl.load(residual) if residual.memory_type == ax.MemoryType.DDR else residual
    y = ax.dsl.load(branch) if branch.memory_type == ax.MemoryType.DDR else branch
    s = ax.dsl.load(injection) if injection.memory_type == ax.MemoryType.DDR else injection
    contribution = ax.dsl.mul(
        s.reshape(rows, branches, 1),
        y.reshape(rows, 1, hidden),
        output_dtype=ax.fp32,
    )
    result = ax.dsl.add(value, contribution, output_dtype=output.dtype)
    if output.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(result, r=output)
    else:
        ax.dsl.move(result, r=output)
    return output


def _hc_write_tiled_sharded(res_mid, moe_out, injection_ffn, res_out, rows, hc_tile=HC_TILE):
    """Exact published sharded HC FFN write (Q38_MOE_HC_SHARD=1)."""
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    width = HIDDEN // cores
    hs = slice(core * width, (core + 1) * width)
    for start in range(0, rows, hc_tile):
        stop = min(start + hc_tile, rows)
        _hc_write(
            res_mid[start:stop, :, hs],
            moe_out[start:stop, hs],
            injection_ffn[start:stop],
            res_out[start:stop, :, hs],
        )
    return res_out


def build_pre_moe_upwrap_kernel(
    run_mode: str = "CRUN",
    dump_dsl_perf: bool = False,
    dump_path: str | None = None,
):
    opts = {
        "run_mode": ax.RunMode(run_mode),
        "enable_cache": False,
    }
    if dump_dsl_perf:
        opts["dump_dsl_perf"] = True
        if dump_path is not None:
            opts["dump_path"] = dump_path

    skip_hc = os.environ.get("R48_SKIP_HC_WRITE", "0") == "1"
    chunk_size = int(os.environ.get("R48_CHUNK_SIZE", "128"))

    include_valid = os.environ.get("R48_NO_VALID_TOKENS", "0") != "1"

    def _impl(
        res_mid,
        layer_index,
        mixed_ffn,
        injection_ffn,
        moe_scratch,
        moe_out,
        res_out,
        *,
        hc_ffn_down=None,
        hc_ffn_inject=None,
        hc_ffn_norm=None,
        hc_ffn_up=None,
        moe_expert_down=None,
        moe_expert_down_scale=None,
        moe_expert_down_scale2=None,
        moe_expert_gate_up=None,
        moe_expert_gate_up_scale=None,
        moe_expert_gate_up_scale2=None,
        moe_route=None,
        moe_route_scale=None,
        moe_route_scale2=None,
        moe_shared_down_proj=None,
        moe_shared_down_proj_scale=None,
        moe_shared_gate=None,
        moe_shared_gate_proj=None,
        moe_shared_gate_proj_scale=None,
        moe_shared_up_proj=None,
        moe_shared_up_proj_scale=None,
    ):
        rows = int(res_mid.shape[0])
        assert res_mid.shape[1:] == (BRANCHES, HIDDEN)
        assert mixed_ffn.shape == (rows, HIDDEN)
        assert injection_ffn.shape == (rows, BRANCHES)
        assert moe_out.shape == (rows, HIDDEN)
        assert res_out is not res_mid
        layer_idx = _stage_scalar(layer_index)
        banks = {}

        # Preserve unused HC FFN views exactly as in published pre_moe_2048.
        _ = (
            _view(banks, hc_ffn_norm, layer_idx),
            _view(banks, hc_ffn_down, layer_idx),
            _view(banks, hc_ffn_up, layer_idx),
            _view(banks, hc_ffn_inject, layer_idx),
        )

        v_route = _view(banks, moe_route, layer_idx)
        v_route_scale = _view(banks, moe_route_scale, layer_idx)
        v_route_scale2 = _view(banks, moe_route_scale2, layer_idx)
        v_shared_gate = _view(banks, moe_shared_gate, layer_idx)
        v_shared_gate_proj = _view(banks, moe_shared_gate_proj, layer_idx)
        v_shared_gate_proj_scale = _view(banks, moe_shared_gate_proj_scale, layer_idx)
        v_shared_up_proj = _view(banks, moe_shared_up_proj, layer_idx)
        v_shared_up_proj_scale = _view(banks, moe_shared_up_proj_scale, layer_idx)
        v_shared_down_proj = _view(banks, moe_shared_down_proj, layer_idx)
        v_shared_down_proj_scale = _view(banks, moe_shared_down_proj_scale, layer_idx)
        v_gate_up = _view(banks, moe_expert_gate_up, layer_idx)
        v_gate_up_scale = _view(banks, moe_expert_gate_up_scale, layer_idx)
        v_gate_up_scale2 = _view(banks, moe_expert_gate_up_scale2, layer_idx)
        v_down = _view(banks, moe_expert_down, layer_idx)
        v_down_scale = _view(banks, moe_expert_down_scale, layer_idx)
        v_down_scale2 = _view(banks, moe_expert_down_scale2, layer_idx)

        # Shared experts use MXFP8/E8M0 in the published bank (no scale2 input).
        # Pass an OCM unit scalar so no extra graph input is created.
        unit_scale2 = ax.dsl.full((1,), ax.fp32, fill_value=1)

        upstream_moe_experts(
            mixed_ffn,
            input_norm_w=None,
            w_route=v_route,
            w_scale_route=v_route_scale,
            w_scale2_route=v_route_scale2,
            shared_expert_gate=v_shared_gate,
            w_shared_expert_mlp_gate=v_shared_gate_proj,
            w_scale_shared_expert_mlp_gate=v_shared_gate_proj_scale,
            w_scale2_shared_expert_mlp_gate=unit_scale2,
            w_shared_expert_mlp_up=v_shared_up_proj,
            w_scale_shared_expert_mlp_up=v_shared_up_proj_scale,
            w_scale2_shared_expert_mlp_up=unit_scale2,
            w_shared_expert_mlp_down=v_shared_down_proj,
            w_scale_shared_expert_mlp_down=v_shared_down_proj_scale,
            w_scale2_shared_expert_mlp_down=unit_scale2,
            w_gate=v_gate_up,
            w_scale_gate=v_gate_up_scale,
            w_scale2_gate=v_gate_up_scale2,
            w_up=v_gate_up,
            w_scale_up=v_gate_up_scale,
            w_scale2_up=v_gate_up_scale2,
            w_down=v_down,
            w_scale_down=v_down_scale,
            w_scale2_down=v_down_scale2,
            output_ax=moe_out,
            chunk_size=chunk_size,
            norm_eps=1e-6,
            top_k=MOE_TOP_K,
            num_experts=NUM_EXPERTS,
            norm_topk_prob=True,
            add_residual=False,
            fused_gate_up=True,
            prefill_input_resident=False,
            router_dtype=ax.bf16,
            banks=banks,
        )
        axd.pub(moe_out)
        axd.sub(moe_out)
        if not skip_hc:
            _hc_write_tiled_sharded(res_mid, moe_out, injection_ffn, res_out, rows, hc_tile=HC_TILE)
        return res_out


    if include_valid:
        @ax.builder(**opts)
        def pre_moe_upwrap(
            res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out, res_out, *,
            hc_ffn_down=None, hc_ffn_inject=None, hc_ffn_norm=None, hc_ffn_up=None,
            moe_expert_down=None, moe_expert_down_scale=None, moe_expert_down_scale2=None,
            moe_expert_gate_up=None, moe_expert_gate_up_scale=None, moe_expert_gate_up_scale2=None,
            moe_route=None, moe_route_scale=None, moe_route_scale2=None,
            moe_shared_down_proj=None, moe_shared_down_proj_scale=None, moe_shared_gate=None,
            moe_shared_gate_proj=None, moe_shared_gate_proj_scale=None,
            moe_shared_up_proj=None, moe_shared_up_proj_scale=None,
        ):
            _impl(
                res_mid, layer_index, mixed_ffn, injection_ffn, moe_scratch, moe_out, res_out,
                hc_ffn_down=hc_ffn_down, hc_ffn_inject=hc_ffn_inject, hc_ffn_norm=hc_ffn_norm, hc_ffn_up=hc_ffn_up,
                moe_expert_down=moe_expert_down, moe_expert_down_scale=moe_expert_down_scale, moe_expert_down_scale2=moe_expert_down_scale2,
                moe_expert_gate_up=moe_expert_gate_up, moe_expert_gate_up_scale=moe_expert_gate_up_scale, moe_expert_gate_up_scale2=moe_expert_gate_up_scale2,
                moe_route=moe_route, moe_route_scale=moe_route_scale, moe_route_scale2=moe_route_scale2,
                moe_shared_down_proj=moe_shared_down_proj, moe_shared_down_proj_scale=moe_shared_down_proj_scale, moe_shared_gate=moe_shared_gate,
                moe_shared_gate_proj=moe_shared_gate_proj, moe_shared_gate_proj_scale=moe_shared_gate_proj_scale,
                moe_shared_up_proj=moe_shared_up_proj, moe_shared_up_proj_scale=moe_shared_up_proj_scale,
            )
            return res_out
        return pre_moe_upwrap

    @ax.builder(**opts)
    def pre_moe_upwrap_novt(
        res_mid, layer_index, mixed_ffn, injection_ffn, moe_scratch, moe_out, res_out, *,
        hc_ffn_down=None, hc_ffn_inject=None, hc_ffn_norm=None, hc_ffn_up=None,
        moe_expert_down=None, moe_expert_down_scale=None, moe_expert_down_scale2=None,
        moe_expert_gate_up=None, moe_expert_gate_up_scale=None, moe_expert_gate_up_scale2=None,
        moe_route=None, moe_route_scale=None, moe_route_scale2=None,
        moe_shared_down_proj=None, moe_shared_down_proj_scale=None, moe_shared_gate=None,
        moe_shared_gate_proj=None, moe_shared_gate_proj_scale=None,
        moe_shared_up_proj=None, moe_shared_up_proj_scale=None,
    ):
        _impl(
            res_mid, layer_index, mixed_ffn, injection_ffn, moe_scratch, moe_out, res_out,
            hc_ffn_down=hc_ffn_down, hc_ffn_inject=hc_ffn_inject, hc_ffn_norm=hc_ffn_norm, hc_ffn_up=hc_ffn_up,
            moe_expert_down=moe_expert_down, moe_expert_down_scale=moe_expert_down_scale, moe_expert_down_scale2=moe_expert_down_scale2,
            moe_expert_gate_up=moe_expert_gate_up, moe_expert_gate_up_scale=moe_expert_gate_up_scale, moe_expert_gate_up_scale2=moe_expert_gate_up_scale2,
            moe_route=moe_route, moe_route_scale=moe_route_scale, moe_route_scale2=moe_route_scale2,
            moe_shared_down_proj=moe_shared_down_proj, moe_shared_down_proj_scale=moe_shared_down_proj_scale, moe_shared_gate=moe_shared_gate,
            moe_shared_gate_proj=moe_shared_gate_proj, moe_shared_gate_proj_scale=moe_shared_gate_proj_scale,
            moe_shared_up_proj=moe_shared_up_proj, moe_shared_up_proj_scale=moe_shared_up_proj_scale,
        )
        return res_out
    return pre_moe_upwrap_novt


__all__ = ["WEIGHT_BANK_NAMES", "build_pre_moe_upwrap_kernel"]
