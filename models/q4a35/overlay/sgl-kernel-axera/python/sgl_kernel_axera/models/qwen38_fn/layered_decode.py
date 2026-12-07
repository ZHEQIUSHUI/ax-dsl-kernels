"""One-token decode kernels for host-scheduled Flash-Next decode.

Each kernel covers exactly one physical layer, or the PLE/final-head call.
The host owns the FP32 residual ping-pong.  Every cross-stage activation is a
positional IO slot; no kernel creates an internal DDR activation.
"""

import inspect
import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _gdn_weights_at,
    _hc_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    QSA_DIM,
    QSA_HEADS,
    SELECTED_SLOTS,
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
    _view,
    lm_head_value,
)
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.ops import (
    bank_linear,
    dense_scale_group,
    hc_read,
    sigmoid_exp,
)
from sgl_kernel_axera.models.qwen38_fn.ple import ple_value_branched as _ple_value_branched
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


_HC_NAMES = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    *dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES),
)
_QSA_NAMES = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
    *dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES),
)
_MOE_NAMES = (
    "moe_route", "moe_route_scale", "moe_route_scale2",
    "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
    "moe_shared_down_proj", "moe_expert_gate_up",
    "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale",
    "moe_expert_down_scale2",
    *dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES),
)


def _stage_scalar(value):
    """A bank index that feeds fma_float cannot be read directly from DDR."""
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _weights_at(weights, banks, index, names):
    return {
        name: None if weights[name] is None else _view(banks, weights[name], index)
        for name in names
    }


def _qsa_weights_at(weights, banks, qsa_index):
    raw = _weights_at(weights, banks, qsa_index, _QSA_NAMES)
    result = {
        "w_q": raw["qsa_w_q"],
        "w_k": raw["qsa_w_k"],
        "w_v": raw["qsa_w_v"],
        "w_o": raw["qsa_w_o"],
        "q_norm": raw["qsa_q_norm"],
        "k_norm": raw["qsa_k_norm"],
        "w_index_qk": raw["qsa_w_index_qk"],
        "index_q_norm": raw["qsa_index_q_norm"],
        "index_k_norm": raw["qsa_index_k_norm"],
        "cache": raw["qsa_cache"],
        "raw": raw["qsa_raw"],
        "pooled": raw["qsa_pooled"],
    }
    if dense_nvfp4.enabled("qsa"):
        for projection in ("q", "k", "v", "o"):
            for suffix in ("scale", "scale2"):
                bank = f"qsa_w_{projection}_{suffix}"
                if bank in raw:
                    result[f"w_{projection}_{suffix}"] = raw[bank]
        if "qsa_w_index_qk_scale" in raw:
            result["w_index_qk_scale"] = raw["qsa_w_index_qk_scale"]
        if "qsa_w_index_q_scale2" in raw:
            result["w_index_q_scale2"] = raw["qsa_w_index_q_scale2"]
            result["w_index_k_scale2"] = raw["qsa_w_index_k_scale2"]
    return result


def _decode_qsa_tiling():
    """Pin decode QSA to one query; only forward tiling kwargs the installed
    ``qsa_layer_value`` understands (R10-P added them for prefill)."""
    params = inspect.signature(qsa_layer_value).parameters
    kwargs = {}
    if "attention_tile" in params:
        kwargs["attention_tile"] = 64
    if "attention_query_batch" in params:
        kwargs["attention_query_batch"] = 1
    return kwargs


def _qsa_layer_decode(mixed, branch, weights, banks, rows, ctx):
    """Decode QSA body pinned to one query and a 64-slot attention tile.

    ``layered_qsa._qsa_layer_q`` also serves prefill, whose R10-P tuning uses a
    256-slot tile and query batch 8; decode has one query, so batch 8 violates
    ``tokens % query_batch == 0``.  Keep decode independent of those constants.
    """
    q_all = ax.dsl.create_tensor(
        (rows, QSA_HEADS, QSA_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    selected = ax.dsl.create_tensor(
        (rows, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM,
    )
    attention = ax.dsl.create_tensor(
        (rows, QSA_HEADS, QSA_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    qsa_layer_value(
        mixed, ctx["positions"], ctx["pages"], ctx["kv_length"],
        ctx["query_count"], ctx["cache_location"], ctx["prefix"],
        ctx["q_cos"], ctx["q_sin"], ctx["index_cos"], ctx["index_sin"],
        weights["cache"], weights["raw"], weights["pooled"],
        q_all, selected, attention, branch.reshape(1, rows, HIDDEN),
        w_q=weights["w_q"], w_k=weights["w_k"], w_v=weights["w_v"],
        w_o=weights["w_o"], q_norm=weights["q_norm"],
        k_norm=weights["k_norm"], w_index_qk=weights["w_index_qk"],
        index_q_norm=weights["index_q_norm"],
        index_k_norm=weights["index_k_norm"], banks=banks,
        valid_tokens=ctx["valid_tokens"],
        cos_block_base=ctx["cos_block_base"],
        indexer_clamp_idle_pool=True,
        dynamic_attention_slots=True,
        **_decode_qsa_tiling(),
        **{key: weights[key] for key in (
            "w_q_scale", "w_q_scale2", "w_k_scale", "w_k_scale2",
            "w_v_scale", "w_v_scale2", "w_o_scale", "w_o_scale2",
            "w_index_qk_scale", "w_index_q_scale2", "w_index_k_scale2",
        ) if key in weights},
    )
    axd.pub(branch)
    axd.sub(branch)


def _assert_decode_io(res_in, res_out, res_mid):
    assert res_in.shape == (1, BRANCHES, HIDDEN), res_in.shape
    assert res_out is not res_in
    assert res_mid is not res_in and res_mid is not res_out


def _hc_read_core0(residual, weights, banks, rows, tag, io_mixed=None, io_inj=None):
    """Decode HC read with a single weight reader and a shared broadcast.

    The original ``hc_read`` math runs unchanged on core 0; the other cores
    consume its mixed/injection vectors through SHARED_OCM.  This removes the
    four-fold duplicate weight read without introducing a second numerical
    path (sharded reduction order perturbed GDN's state under CRUN).
    """
    core = ax.program_id(0)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_dec_hc_mixed_c0_{tag}",
    )
    injection = None
    if weights[3] is not None:
        injection = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_hc_inject_c0_{tag}",
        )
    if core == 0:
        local_mixed, local_injection = hc_read(
            residual[0:rows], weights[0], weights[1], weights[2], weights[3],
            banks=banks,
            w_down_scale=weights[4] if len(weights) > 4 else None,
            w_down_scale2=weights[5] if len(weights) > 5 else None,
            w_up_scale=weights[6] if len(weights) > 6 else None,
            w_up_scale2=weights[7] if len(weights) > 7 else None,
        )
        ax.dsl.move(local_mixed, r=mixed)
        if injection is not None:
            ax.dsl.move(local_injection, r=injection)
    axd.pub(mixed)
    axd.sub(mixed)
    if injection is not None:
        axd.pub(injection)
        axd.sub(injection)
    if io_mixed is not None:
        ax.dsl.store(mixed, r=io_mixed)
    if io_inj is not None and injection is not None:
        ax.dsl.store(injection, r=io_inj)
    return mixed, injection


# ``Q38_DEC_HC=colshard`` spreads the decode hyper-connection read across the
# four cores.  The down projection is sharded by output row and the up projection
# by hidden column, so the result is bit-identical to the single-reader path: a
# row of both matmuls is an independent FP32-accumulated dot product, and the
# bf16 staging of ``projected`` is exact because the divisor is a power of two.
# The 320-value down result is exchanged through the existing ``branch`` shared
# tensor, so no new SHARED_OCM allocation is introduced (the R8-D sharded build
# corrupted GDN state precisely by adding shared tensors).
_DEC_HC_MODE = os.environ.get("Q38_DEC_HC", "core0")
# The down projection is only 64 output rows per core in decode.  A wider IC
# wave reduces the number of MatMul/wave boundaries without changing bytes or
# accumulation semantics.  Keep the production default at the generic 1024.
_DEC_HC_IC_TILE = int(os.environ.get("Q38_HC_DEC_IC_TILE", "1024"))
# Decode down-projection alternative: split the 8192-wide K axis across the
# four cores instead of splitting the 256 output rows.  Each core then issues
# one 256x2048 FP8 wave (same bytes, four times wider N) and the cores reduce
# four tiny FP32 partials.  The default keeps the production row shard.
_DEC_HC_KSPLIT = os.environ.get("Q38_HC_DEC_KSPLIT", "0") == "1"


def _hc_read_colshard(
    residual, weights, banks, rows, tag, mixed, injection, scratch,
    io_mixed=None, io_inj=None,
):
    core = ax.program_id(0)
    # The FP8 weight tuple carries four optional scale slots after the four
    # projections; keep them indexable below while unpacking only the tensors.
    norm_weight, w_down, w_up, w_inject = weights[:4]
    w_down_scale = weights[4] if len(weights) > 4 else None
    w_down_scale2 = weights[5] if len(weights) > 5 else None
    w_up_scale = weights[6] if len(weights) > 6 else None
    w_up_scale2 = weights[7] if len(weights) > 7 else None
    branches, hidden = residual.shape[1], residual.shape[2]
    assert hidden % 4 == 0 and w_down.shape[0] % 4 == 0
    hidden_pc = hidden // 4
    proj_pc = w_down.shape[0] // 4
    cols = slice(core * hidden_pc, (core + 1) * hidden_pc)
    proj_rows = slice(core * proj_pc, (core + 1) * proj_pc)

    norm = load_tile(norm_weight, banks=banks)
    value = (
        ax.dsl.load(residual)
        if residual.memory_type == ax.MemoryType.DDR
        else residual
    )
    gain = ax.dsl.add(norm, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)
    grouped = value.reshape(rows, branches, hidden)
    normalized = rmsnorm(
        grouped, gain.reshape(1, branches, hidden), eps=1e-6,
        output_dtype=ax.bf16,
    )
    flat = normalized.reshape(rows, branches * hidden)

    on_ddr = scratch.memory_type == ax.MemoryType.DDR
    if _DEC_HC_KSPLIT and rows == 1:
        # K shard: core ``c`` owns hidden columns [c*span:(c+1)*span] of every
        # branch.  The four FP32 partials reduce to the full 256-row result.
        span = flat.shape[-1] // 4
        kslice = slice(core * span, (core + 1) * span)
        group = (
            dense_scale_group(w_down_scale) if w_down_scale is not None else 0
        )
        scale_slice = slice(core * span // group, (core + 1) * span // group)
        partial = bank_linear(
            flat[:, kslice], w_down[:, kslice], f"q38fn_dec_hc_downksplit_{tag}",
            banks=banks, ic_tile=span, oc_tile=w_down.shape[0],
            weight_scale=(
                None if w_down_scale is None else w_down_scale[:, scale_slice]
            ),
            weight_scale2=w_down_scale2, output_dtype=ax.fp32,
        )
        parts = ax.dsl.create_tensor(
            (4, w_down.shape[0]), ax.fp32, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_hc_downparts_{tag}",
        )
        ax.dsl.move(partial, r=parts[core : core + 1])
        axd.pub(parts)
        axd.sub(parts)
        projected = ax.dsl.sum(parts, dim=0, keepdim=True, output_dtype=ax.fp32)
        # Reuse the caller's scratch tile so the shared-OCM operand still has
        # a producer; every core reduces the same four partials.
        ax.dsl.move(
            ax.dsl.cast(projected, dtype=ax.bf16),
            r=scratch[:, : w_down.shape[0]],
        )
        axd.pub(scratch)
        axd.sub(scratch)
        projected = scratch[:, : w_down.shape[0]]
    else:
        # Down projection: this core owns ``proj_pc`` output rows.  Each row is
        # the same FP32 dot product the single-reader path computes, just fewer
        # rows.
        projected_shard = bank_linear(
            flat, w_down[proj_rows, :], f"q38fn_dec_hc_downshard_{tag}",
            banks=banks, ic_tile=_DEC_HC_IC_TILE, oc_tile=proj_pc,
            weight_scale=None if w_down_scale is None else w_down_scale[proj_rows, :],
            weight_scale2=w_down_scale2,
        )
        if on_ddr:
            ax.dsl.store(projected_shard, r=scratch[:, proj_rows])
        else:
            ax.dsl.move(projected_shard, r=scratch[:, proj_rows])
        axd.pub(scratch)
        axd.sub(scratch)
        projected = (
            ax.dsl.load(scratch[:, : w_down.shape[0]])
            if on_ddr else scratch[:, : w_down.shape[0]]
        )
    low_rank = ax.dsl.silu(
        ax.dsl.div(
            projected, ax.dsl.full((1,), ax.fp32, branches),
            output_dtype=ax.bf16,
        ),
        output_dtype=ax.bf16,
    )

    # Up projection: this core owns one hidden-column band of every branch.
    total = None
    for branch in range(branches):
        row0 = branch * hidden + core * hidden_pc
        logits = bank_linear(
            low_rank, w_up[row0 : row0 + hidden_pc, :],
            f"q38fn_dec_hc_upshard_b{branch}_{tag}", banks=banks,
            oc_tile=hidden_pc,
            weight_scale=(
                None if w_up_scale is None
                else w_up_scale[row0 : row0 + hidden_pc, :]
            ),
            weight_scale2=w_up_scale2,
        )
        gate = sigmoid_exp(logits, ax.bf16)
        weighted = ax.dsl.mul(
            gate, normalized[:, branch : branch + 1, cols].reshape(rows, hidden_pc),
            output_dtype=ax.bf16,
        )
        total = weighted if total is None else ax.dsl.add(
            total, weighted, output_dtype=ax.fp32,
        )
    mixed_shard = ax.dsl.div(
        total, ax.dsl.full((1,), ax.fp32, branches), output_dtype=ax.bf16,
    )
    ax.dsl.move(mixed_shard, r=mixed[:, cols])

    if injection is not None and w_inject is not None:
        write_logits = bank_linear(
            flat, w_inject[core : core + 1, :],
            f"q38fn_dec_hc_injshard_{tag}", banks=banks, oc_tile=1,
        )
        inj = ax.dsl.mul(
            sigmoid_exp(
                ax.dsl.div(
                    write_logits, ax.dsl.full((1,), ax.fp32, branches),
                    output_dtype=ax.bf16,
                ),
                ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        ax.dsl.move(inj, r=injection[:, core : core + 1])

    axd.pub(mixed)
    axd.sub(mixed)
    if injection is not None:
        axd.pub(injection)
        axd.sub(injection)
    if core == 0:
        if io_mixed is not None:
            ax.dsl.store(mixed, r=io_mixed)
        if io_inj is not None and injection is not None:
            ax.dsl.store(injection, r=io_inj)


def _hc_read_repl(
    residual, weights, banks, rows, tag, io_mixed=None, io_inj=None,
):
    """Shard only the (large) up projection across cores; replicate the small
    down projection.  No shared scratch and no extra publication on GDN's
    ``branch`` tensor, so the OCM layout matches the core0 baseline."""
    core = ax.program_id(0)
    norm_weight, w_down, w_up, w_inject = weights
    w_down_scale = weights[4] if len(weights) > 4 else None
    w_down_scale2 = weights[5] if len(weights) > 5 else None
    w_up_scale = weights[6] if len(weights) > 6 else None
    w_up_scale2 = weights[7] if len(weights) > 7 else None
    branches, hidden = residual.shape[1], residual.shape[2]
    hidden_pc = hidden // 4
    cols = slice(core * hidden_pc, (core + 1) * hidden_pc)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_dec_hc_mixed_{tag}",
    )
    injection = None
    if weights[3] is not None:
        injection = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_hc_inject_{tag}",
        )

    norm = load_tile(norm_weight, banks=banks)
    value = (
        ax.dsl.load(residual)
        if residual.memory_type == ax.MemoryType.DDR
        else residual
    )
    gain = ax.dsl.add(norm, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)
    grouped = value.reshape(rows, branches, hidden)
    normalized = rmsnorm(
        grouped, gain.reshape(1, branches, hidden), eps=1e-6,
        output_dtype=ax.bf16,
    )
    flat = normalized.reshape(rows, branches * hidden)
    projected = bank_linear(
        flat, w_down, f"q38fn_dec_hc_repl_down_{tag}", banks=banks,
        oc_tile=ACTIVE.hc_lowrank,
        weight_scale=w_down_scale, weight_scale2=w_down_scale2,
    )
    low_rank = ax.dsl.silu(
        ax.dsl.div(
            projected, ax.dsl.full((1,), ax.fp32, branches),
            output_dtype=ax.bf16,
        ),
        output_dtype=ax.bf16,
    )
    total = None
    for branch in range(branches):
        row0 = branch * hidden + core * hidden_pc
        logits = bank_linear(
            low_rank, w_up[row0 : row0 + hidden_pc, :],
            f"q38fn_dec_hc_repl_up_b{branch}_{tag}", banks=banks,
            oc_tile=hidden_pc,
            weight_scale=(
                None if w_up_scale is None
                else w_up_scale[row0 : row0 + hidden_pc, :]
            ),
            weight_scale2=w_up_scale2,
        )
        gate = sigmoid_exp(logits, ax.bf16)
        weighted = ax.dsl.mul(
            gate, normalized[:, branch : branch + 1, cols].reshape(rows, hidden_pc),
            output_dtype=ax.bf16,
        )
        total = weighted if total is None else ax.dsl.add(
            total, weighted, output_dtype=ax.fp32,
        )
    mixed_shard = ax.dsl.div(
        total, ax.dsl.full((1,), ax.fp32, branches), output_dtype=ax.bf16,
    )
    ax.dsl.move(mixed_shard, r=mixed[:, cols])
    if injection is not None and w_inject is not None:
        write_logits = bank_linear(
            flat, w_inject[core : core + 1, :],
            f"q38fn_dec_hc_repl_inj_{tag}", banks=banks, oc_tile=1,
        )
        inj = ax.dsl.mul(
            sigmoid_exp(
                ax.dsl.div(
                    write_logits, ax.dsl.full((1,), ax.fp32, branches),
                    output_dtype=ax.bf16,
                ),
                ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        ax.dsl.move(inj, r=injection[:, core : core + 1])
    axd.pub(mixed)
    axd.sub(mixed)
    if injection is not None:
        axd.pub(injection)
        axd.sub(injection)
    if core == 0:
        if io_mixed is not None:
            ax.dsl.store(mixed, r=io_mixed)
        if io_inj is not None and injection is not None:
            ax.dsl.store(injection, r=io_inj)
    return mixed, injection


def _hc_read_branchshard(
    residual, weights, banks, rows, tag, mixed, injection, scratch,
    io_mixed=None, io_inj=None,
):
    """Shard the HC up projection by branch instead of hidden columns.

    Each core owns one contiguous 2048-row branch of ``w_up``, so the FP8
    decode path issues one larger matmul instead of four 512-row matmuls.  The
    four bf16 branch products are exchanged through a 16 KiB shared tensor and
    reduced in the same FP32 order as ``_hc_read_colshard``.  The down
    projection remains column-sharded with the existing 320-value scratch.
    """
    core = ax.program_id(0)
    norm_weight, w_down, w_up, w_inject = weights[:4]
    w_down_scale = weights[4] if len(weights) > 4 else None
    w_down_scale2 = weights[5] if len(weights) > 5 else None
    w_up_scale = weights[6] if len(weights) > 6 else None
    w_up_scale2 = weights[7] if len(weights) > 7 else None
    branches, hidden = residual.shape[1], residual.shape[2]
    assert hidden % 4 == 0 and w_down.shape[0] % 4 == 0
    hidden_pc = hidden // 4
    proj_pc = w_down.shape[0] // 4
    cols = slice(core * hidden_pc, (core + 1) * hidden_pc)
    proj_rows = slice(core * proj_pc, (core + 1) * proj_pc)

    norm = load_tile(norm_weight, banks=banks)
    value = (
        ax.dsl.load(residual)
        if residual.memory_type == ax.MemoryType.DDR
        else residual
    )
    gain = ax.dsl.add(norm, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)
    grouped = value.reshape(rows, branches, hidden)
    normalized = rmsnorm(
        grouped, gain.reshape(1, branches, hidden), eps=1e-6,
        output_dtype=ax.bf16,
    )
    flat = normalized.reshape(rows, branches * hidden)

    projected_shard = bank_linear(
        flat, w_down[proj_rows, :], f"q38fn_dec_hc_downshard_{tag}",
        banks=banks, oc_tile=proj_pc,
        weight_scale=None if w_down_scale is None else w_down_scale[proj_rows, :],
        weight_scale2=w_down_scale2,
    )
    on_ddr = scratch.memory_type == ax.MemoryType.DDR
    if on_ddr:
        ax.dsl.store(projected_shard, r=scratch[:, proj_rows])
    else:
        ax.dsl.move(projected_shard, r=scratch[:, proj_rows])
    axd.pub(scratch)
    axd.sub(scratch)
    projected = (
        ax.dsl.load(scratch[:, : w_down.shape[0]])
        if on_ddr else scratch[:, : w_down.shape[0]]
    )
    low_rank = ax.dsl.silu(
        ax.dsl.div(
            projected, ax.dsl.full((1,), ax.fp32, branches),
            output_dtype=ax.bf16,
        ),
        output_dtype=ax.bf16,
    )

    branch = core
    row0 = branch * hidden
    logits = bank_linear(
        low_rank, w_up[row0 : row0 + hidden, :],
        f"q38fn_dec_hc_branch_up_{tag}", banks=banks,
        oc_tile=hidden,
        weight_scale=(
            None if w_up_scale is None else w_up_scale[row0 : row0 + hidden, :]
        ),
        weight_scale2=w_up_scale2,
    )
    weighted = ax.dsl.mul(
        sigmoid_exp(logits, ax.bf16),
        normalized[:, branch : branch + 1, :].reshape(rows, hidden),
        output_dtype=ax.bf16,
    )
    branch_products = ax.dsl.create_tensor(
        (branches, rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_dec_hc_branch_products_{tag}",
    )
    ax.dsl.move(
        weighted.reshape(1, rows, hidden),
        r=branch_products[core : core + 1],
    )
    axd.pub(branch_products)
    axd.sub(branch_products)
    total = branch_products[0:1].reshape(rows, hidden)
    for other in range(1, branches):
        total = ax.dsl.add(
            total,
            branch_products[other : other + 1].reshape(rows, hidden),
            output_dtype=ax.fp32,
        )
    mixed_all = ax.dsl.div(
        total, ax.dsl.full((1,), ax.fp32, branches), output_dtype=ax.bf16,
    )
    ax.dsl.move(mixed_all[:, cols], r=mixed[:, cols])

    if injection is not None and w_inject is not None:
        write_logits = bank_linear(
            flat, w_inject[core : core + 1, :],
            f"q38fn_dec_hc_injshard_{tag}", banks=banks, oc_tile=1,
        )
        inj = ax.dsl.mul(
            sigmoid_exp(
                ax.dsl.div(
                    write_logits, ax.dsl.full((1,), ax.fp32, branches),
                    output_dtype=ax.bf16,
                ),
                ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        ax.dsl.move(inj, r=injection[:, core : core + 1])

    axd.pub(mixed)
    axd.sub(mixed)
    if injection is not None:
        axd.pub(injection)
        axd.sub(injection)
    if core == 0:
        if io_mixed is not None:
            ax.dsl.store(mixed, r=io_mixed)
        if io_inj is not None and injection is not None:
            ax.dsl.store(injection, r=io_inj)
    return mixed, injection


def _hc_read_dec(
    residual, weights, banks, rows, tag, scratch=None, ddr_scratch=None,
    io_mixed=None, io_inj=None,
):
    """Decode HC read; column-sharded when enabled, core0-only otherwise."""
    if _DEC_HC_MODE == "colshard_ddr" and ddr_scratch is not None:
        mixed = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_hc_mixed_{tag}",
        )
        injection = None
        if weights[3] is not None:
            injection = ax.dsl.create_tensor(
                (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
                name=f"q38fn_dec_hc_inject_{tag}",
            )
        _hc_read_colshard(
            residual, weights, banks, rows, tag, mixed, injection, ddr_scratch,
            io_mixed=io_mixed, io_inj=io_inj,
        )
        return mixed, injection
    if _DEC_HC_MODE == "repl":
        return _hc_read_repl(
            residual, weights, banks, rows, tag,
            io_mixed=io_mixed, io_inj=io_inj,
        )
    if _DEC_HC_MODE == "colshard" and scratch is not None:
        mixed = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_hc_mixed_{tag}",
        )
        injection = None
        if weights[3] is not None:
            injection = ax.dsl.create_tensor(
                (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
                name=f"q38fn_dec_hc_inject_{tag}",
            )
        _hc_read_colshard(
            residual, weights, banks, rows, tag, mixed, injection, scratch,
            io_mixed=io_mixed, io_inj=io_inj,
        )
        return mixed, injection
    if _DEC_HC_MODE == "branch" and scratch is not None:
        mixed = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_hc_mixed_{tag}",
        )
        injection = None
        if weights[3] is not None:
            injection = ax.dsl.create_tensor(
                (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
                name=f"q38fn_dec_hc_inject_{tag}",
            )
        _hc_read_branchshard(
            residual, weights, banks, rows, tag, mixed, injection, scratch,
            io_mixed=io_mixed, io_inj=io_inj,
        )
        return mixed, injection
    return _hc_read_core0(
        residual, weights, banks, rows, tag, io_mixed=io_mixed, io_inj=io_inj,
    )


def _dec_gdn_impl(
    res_in,
    layer_index,
    gdn_index,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    tag_suffix="",
    **weights,
):
    _assert_decode_io(res_in, res_out, res_mid)
    rows = 1
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer_index)
    branch = (
        ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_gdn_branch{tag_suffix}",
        )
        if _DEC_HC_MODE == "colshard" else None
    )
    tag_attn = f"dec_attn{tag_suffix}"
    tag_ffn = f"dec_ffn{tag_suffix}"
    mixed, injection = _hc_read_dec(
        res_in, hc_attn, banks, rows, tag_attn, scratch=branch,
        io_mixed=mixed_attn, io_inj=injection_attn, ddr_scratch=moe_out,
    )
    if branch is None:
        branch = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_gdn_branch{tag_suffix}",
        )
    _gdn_layer(
        mixed, branch, _gdn_weights_at(weights, banks, gdn_index),
        banks, rows, None,
        prior_state_scale=state_active,
        fresh_prefill=False,
        name_suffix=tag_suffix,
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, tag_attn, out=res_mid,
    )
    mixed, injection = _hc_read_dec(
        res_mid, hc_ffn, banks, rows, tag_ffn, scratch=branch,
        io_mixed=mixed_ffn, io_inj=injection_ffn, ddr_scratch=moe_out,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, tag_ffn, out=res_out,
    )
    return res_out


def dec_gdn_value(
    res_in,
    layer_index,
    gdn_index,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    _dec_gdn_impl(
        res_in, layer_index, gdn_index, state_active, res_out, res_mid,
        mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
        **weights,
    )
    return res_out


def _dec_qsa_impl(
    res_in,
    layer_index,
    qsa_index,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    tag_suffix="",
    **weights,
):
    _assert_decode_io(res_in, res_out, res_mid)
    rows = 1
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer_index)
    ctx = {
        "positions": positions,
        "pages": pages,
        "kv_length": kv_length,
        "query_count": query_count,
        "cache_location": cache_location,
        "prefix": prefix,
        "q_cos": q_cos,
        "q_sin": q_sin,
        "index_cos": index_cos,
        "index_sin": index_sin,
        "cos_block_base": cos_block_base,
        "valid_tokens": None,
    }
    branch = (
        ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_qsa_branch{tag_suffix}",
        )
        if _DEC_HC_MODE == "colshard" else None
    )
    tag_attn = f"dec_attn{tag_suffix}"
    tag_ffn = f"dec_ffn{tag_suffix}"
    mixed, injection = _hc_read_dec(
        res_in, hc_attn, banks, rows, tag_attn, scratch=branch,
        io_mixed=mixed_attn, io_inj=injection_attn, ddr_scratch=moe_out,
    )
    if branch is None:
        branch = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_qsa_branch{tag_suffix}",
        )
    _qsa_layer_decode(
        mixed, branch, _qsa_weights_at(weights, banks, qsa_index),
        banks, rows, ctx,
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, tag_attn, out=res_mid,
    )
    mixed, injection = _hc_read_dec(
        res_mid, hc_ffn, banks, rows, tag_ffn, scratch=branch,
        io_mixed=mixed_ffn, io_inj=injection_ffn, ddr_scratch=moe_out,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, tag_ffn, out=res_out,
    )
    return res_out


def dec_qsa_value(
    res_in,
    layer_index,
    qsa_index,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    _dec_qsa_impl(
        res_in, layer_index, qsa_index, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, res_mid, mixed_attn,
        injection_attn, mixed_ffn, injection_ffn, moe_out, **weights,
    )
    return res_out


def _dec_ple_impl(res_in, ple_embd, res_out, tag_suffix="", **weights):
    assert res_in.shape == (1, BRANCHES, HIDDEN), res_in.shape
    assert ple_embd.shape == (1, 1, HIDDEN), ple_embd.shape
    assert res_out is not res_in
    result = _ple_value_branched(
        res_in.reshape(1, 1, BRANCHES, HIDDEN),
        ple_embd,
        weights["ple_key"], weights["ple_value"],
        weights["ple_norm_key"], weights["ple_norm_query"],
        weights["ple_norm_conv"], weights["ple_conv"], weights["ple_state"],
        weights["ple_state"], res_out, history=0,
        w_key_scale=weights.get("ple_key_scale"),
        w_key_scale2=weights.get("ple_key_scale2"),
        w_value_scale=weights.get("ple_value_scale"),
        w_value_scale2=weights.get("ple_value_scale2"),
        name_suffix=tag_suffix,
    )
    return res_out


def dec_ple_value(res_in, ple_embd, res_out, **weights):
    _dec_ple_impl(res_in, ple_embd, res_out, **weights)
    return res_out


def _dec_head_impl(res_in, mixed, logits, tag_suffix="", **weights):
    assert res_in.shape == (1, BRANCHES, HIDDEN), res_in.shape
    assert logits.shape == (1, weights["lm_head"].shape[0]), logits.shape
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    _hc_read_core0(
        res_in,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights.get("final_hc_down_scale"),
            weights.get("final_hc_down_scale2"),
            weights.get("final_hc_up_scale"),
            weights.get("final_hc_up_scale2"),
        ),
        banks, 1, f"dec_final{tag_suffix}", io_mixed=mixed,
    )
    lm_head_value(
        mixed, weights["lm_head"], logits,
        weight_scale=weights.get("lm_head_scale"),
        weight_scale2=weights.get("lm_head_scale2"),
        name_prefix=f"q38fn_lm_head{tag_suffix}",
    )
    return logits


def dec_head_value(res_in, mixed, logits, **weights):
    _dec_head_impl(res_in, mixed, logits, **weights)
    return logits


_HC = set(_HC_NAMES)
_MOE = set(_MOE_NAMES)
_GDN = {
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
    *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
}
_QSA = set(_QSA_NAMES)
_PLE = {
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv",
    "ple_conv", "ple_state",
    *dense_nvfp4.names("ple", dense_nvfp4.PLE_SCALE_NAMES),
}


dec_gdn_kernel = create_kernel(
    dec_gdn_value, _HC | _GDN | _MOE, run_mode=RUN_MODE,
)
dec_qsa_kernel = create_kernel(
    dec_qsa_value, _HC | _QSA | _MOE, run_mode=RUN_MODE,
)
dec_ple_kernel = create_kernel(
    dec_ple_value, _PLE, run_mode=RUN_MODE,
)
dec_head_kernel = create_kernel(
    dec_head_value,
    {
        "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
        *dense_nvfp4.names("hc", dense_nvfp4.HEAD_SCALE_NAMES[:4]),
        *dense_nvfp4.names("lm_head", dense_nvfp4.HEAD_SCALE_NAMES[4:]),
    },
    run_mode=RUN_MODE,
)


__all__ = [
    "dec_gdn_kernel",
    "dec_qsa_kernel",
    "dec_ple_kernel",
    "dec_head_kernel",
]
