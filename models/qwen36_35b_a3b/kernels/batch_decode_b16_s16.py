"""40-layer fused NP=16 Qwen3.6-35B-A3B Batch-Decode Kernel (S=16, T=1, MAX_SLOTS=16, 256K FP8 Split-KV).

Strict N0/N1 lossless precision (FP32 GDN state, exact single 1/sqrt(256) via w_norm_q, exact FP8 KV ABI).
100% drop-in ABI compatible with `qwen36_batch_decode_b8_s16_256k_fp8kv.axmodel` & `qwen35_moe_sgl.cpp`:
  - Reuses the EXACT s16 persistent state/conv/KV/weight bank ABI (ZERO extra persistent CMM!):
      * `b0_attn_state_in`        [480, 1, 32, 128, 128] FLOAT
      * `b0_attn_q_conv_state_in` [480, 1, 3, 2048]      BFLOAT16
      * `b0_attn_k_conv_state_in` [480, 1, 3, 2048]      BFLOAT16
      * `b0_attn_v_conv_state_in` [480, 1, 3, 4096]      BFLOAT16
      * `b3_kv0 .. b3_kv9`        [1024, 2, 256, 2, 256] FLOAT8E4M3FN
      * 184 identical weight banks `b0_* .. b3_*`
  - Scales ONLY the per-batch tensors from 8 -> 16:
      * `x`              [16, 2048] BFLOAT16 (in-place input/output, OUT[0])
      * `output`         [16, 2048] BFLOAT16 (ping-pong DDR workspace)
      * `position_ids`   [3, 16]    INT32
      * `request_count`  [1]        INT32    (dynamic 1..16 bound; 0 writes to inactive slots!)
      * `mamba_slots`    [16]       INT32
      * `indptr`         [17]       INT32
      * `indices`        [1024]     INT32
      * `valid_kv_len`   [16]       INT32
      * `cache_location` [16, 2]    INT32

Key AX8860P architectural optimizations over batch_decode_b8:
  1. Single-launch 10-block dynamic loop (`ax.dsl.range(0, 10, unroll_factor=1)`) with `switch`
     over `b3_kv0..b3_kv9`, keeping max dynamic loop nesting depth <= 2 (ZERO 3-level nested loops).
  2. GDN B=16:
     - Shared 1-shot NVFP4 Q/K/V/Z/a/b projections across all 16 rows + 16-lane FMR norms.
     - Early 512 KiB FP32 `state_in` DMA at top of each slot body overlapping Conv1D+SiLU + L2Norm + gate.
     - Direct-State Pure-FP32 GDN recurrence (`gdn_direct_step_fp32`) strictly bounded by `request_count`.
     - Contiguous full-IC NVFP4 `w_o` with tile-0 weight load overlapped between `pub` and `sub`!
  3. GQA B=16 (Slot-Parallel, 4 passes/core, Core c owns slots {c, c+4, c+8, c+12}):
     - 4-core parallel K/V projection (Core 0: K0, Core 1: V0, Core 2: K1, Core 3: V1 — zero idle cores!).
     - Single combined 4-tensor `q/k/v/gate` SHARED_OCM barrier.
     - Exact single `1/sqrt(256)` scaling via `w_norm_q` (`paged_decode_attn_slotpar`, `page_unroll=1`
       per Playbook Rule #7 for 6-carry page loops).
     - Same-block `pub/sub(attn_sh)` (Playbook Rule #5) with `w_o` tile-0 load overlapped.
     - 4-core parallel post-barrier FP8 KV scatter guarded by `valid_tokens=request_count`.
  4. MoE B=16 (Dense full-row `[16, 2048]` EP-4 NVFP4):
     - Default `verify_opt` (`_moe_verify_opt`, `unroll_factor=2`, hoisted SHARED_OCM buffers):
       beats `q36_dense` on CRUN cycles at both `b=8` (`3.52M` vs `3.54M`) and `b=16` (`5.93M` vs
       `5.94M`) via overlapped `w_down` DMA between `g_proj` and `u_proj`, and achieves `0.9999997`
       output cosine (`1.0000000` state/conv/kv) against `batch_decode_b8`.
     - Optional `AXDSL_B16_MOE_MODE=q36_dense` switch retained for A/B benchmarking.
"""
from __future__ import annotations

import os
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.gdn_verify import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    gdn_direct_step_fp32,
    gdn_gate,
    gdn_recurrent_step,
    is_nvfp4_weight,
    l2norm_lastdim_fmr16,
    load_pre_attention_residual,
    load_shared_gate_parameters,
    prepare_projection_folded_rmsnorm,
    project_normed_input,
    project_normed_pair,
    rmsnorm_fmr16 as gdn_rmsnorm_fmr16,
    slice_fc_scale,
    stateful_causal_depthwise_conv1d_silu,
    store_row_parallel_o_proj_residual_nmc,
)
from kernels.flash_attn_fp8 import (
    _KV_PROJECTION_TOKEN_TILE,
    _shared_kv_query_head_range,
    gather_rope_cos_sin,
    paged_decode_attn_slotpar,
    prepare_shared_projection_input_fmr16,
    project_component,
    rmsnorm_fmr16 as attn_rmsnorm_fmr16,
    rope_impl,
    store_paged_kv,
)
from kernels.verify_dflash_dyn import _moe_verify_opt, _slot_block_layer
from kernels.qwen36_compact_moe import qwen36_compact_moe_layer


GDN_SLOT_FIELDS = (
    "state_in",
    "q_conv_state_in",
    "k_conv_state_in",
    "v_conv_state_in",
)


def _oproj_shared_nvfp4_prefetched(
    act_sh,
    w_o,
    w_scale_o,
    w_scale2_o,
    pre_residual,
    output,
    core_id,
    core_num,
    *,
    banks=None,
    tag="oproj",
    s2_preloaded=None,
    wt0_preloaded=None,
    st0_preloaded=None,
    oc_tile=256,
):
    """Contiguous full-IC NVFP4 output projection + residual store with optional preloaded tile 0."""
    rows = act_sh.shape[0]
    hidden = pre_residual.shape[-1]
    hidden_per_core = hidden // core_num
    owned_h = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    s2 = s2_preloaded if s2_preloaded is not None else (None if w_scale2_o is None else load_tile(w_scale2_o, banks=banks))
    o_loc = ax.dsl.create_tensor((rows, hidden_per_core), output.dtype, name=f"{tag}_oloc")
    for idx, off in enumerate(range(0, hidden_per_core, oc_tile)):
        t_oc = min(oc_tile, hidden_per_core - off)
        g_sl = slice(core_id * hidden_per_core + off, core_id * hidden_per_core + off + t_oc)
        if idx == 0 and wt0_preloaded is not None:
            wt = wt0_preloaded
            st = st0_preloaded
        else:
            wt = load_tile(w_o[g_sl, :], banks=banks)
            st = None if w_scale_o is None else load_tile(w_scale_o[g_sl, :], banks=banks)
        ax.dsl.matmul(
            act_sh,
            wt,
            w_scale=st,
            w_scale2=s2,
            transposed=True,
            output_dtype=output.dtype,
            r=o_loc[:, off : off + t_oc],
        )
    res_out = ax.dsl.add(
        pre_residual[:, :, owned_h].reshape(rows, hidden_per_core),
        o_loc,
        output_dtype=output.dtype,
    )
    store_tile(res_out.reshape(1, rows, hidden_per_core), r=output[:, :, owned_h], banks=banks)


def gdn_batch_decode_b16_impl(
    x,
    *,
    residual_in=None,
    request_count,
    mamba_slots,
    stage,
    block_index,
    input_banks,
    slot_blocks,
    output,
    residual_out,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
    shared_pre=None,
    shared_normed=None,
):
    """Multi-request 1-token-per-request GDN layer for B=16 with shared NVFP4 projections + early state DMA."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    batch, seq_len, hidden = x.shape
    assert batch == 1 and seq_len in (8, 16), f"Expected [1, 8/16, H], got {x.shape}"

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim
    assert key_heads % core_num == 0 and value_heads % core_num == 0

    key_heads_per_core = key_heads // core_num
    value_heads_per_core = value_heads // core_num
    value_heads_per_key = value_heads // key_heads
    key_head_start = core_id * key_heads_per_core
    value_head_start = core_id * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(key_head_start * key_dim, (key_head_start + key_heads_per_core) * key_dim)
    slice_value = slice(value_head_start * value_dim, (value_head_start + value_heads_per_core) * value_dim)
    slice_value_head = slice(value_head_start, value_head_start + value_heads_per_core)

    # Stage 1: Batch-wide once NVFP4 projections across all B rows (exact folded FMR16 RMSNorm).
    pre_attn = load_pre_attention_residual(
        x, residual_in, core_id, core_num, "gdn_b16_pre_attn", banks=layer_banks, shared_pre=shared_pre
    )
    x_scaled, x_rstd = prepare_projection_folded_rmsnorm(
        pre_attn, attn["input_norm_w"], input_norm_eps, banks=layer_banks
    )

    w_q, w_q_scale, w_q_scale2 = attn["w_q"], attn.get("w_q_scale"), attn.get("w_q_scale2")
    w_k, w_k_scale, w_k_scale2 = attn["w_k"], attn.get("w_k_scale"), attn.get("w_k_scale2")
    w_v, w_v_scale, w_v_scale2 = attn["w_v"], attn.get("w_v_scale"), attn.get("w_v_scale2")
    w_z, w_z_scale, w_z_scale2 = attn["w_z"], attn.get("w_z_scale"), attn.get("w_z_scale2")
    w_a, w_a_scale, w_a_scale2 = attn["w_a"], attn.get("w_a_scale"), attn.get("w_a_scale2")
    w_b, w_b_scale, w_b_scale2 = attn["w_b"], attn.get("w_b_scale"), attn.get("w_b_scale2")

    q_projected, k_projected = project_normed_pair(
        x_scaled, x_rstd,
        w_q[slice_key, :], slice_fc_scale(w_q_scale, slice_key), w_q_scale2,
        w_k[slice_key, :], slice_fc_scale(w_k_scale, slice_key), w_k_scale2,
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
        banks=layer_banks,
    )
    v_projected, z = project_normed_pair(
        x_scaled, x_rstd,
        w_v[slice_value, :], slice_fc_scale(w_v_scale, slice_value), w_v_scale2,
        w_z[slice_value, :], slice_fc_scale(w_z_scale, slice_value), w_z_scale2,
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
        banks=layer_banks,
    )
    z = z.reshape(batch, seq_len, value_heads_per_core, value_dim)
    a = project_normed_input(
        x_scaled, x_rstd,
        w_a[slice_value_head, :], slice_fc_scale(w_a_scale, slice_value_head), w_a_scale2,
        GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
    )
    b = project_normed_input(
        x_scaled, x_rstd,
        w_b[slice_value_head, :], slice_fc_scale(w_b_scale, slice_value_head), w_b_scale2,
        GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
    )

    q_rows = q_projected.reshape(seq_len, local_key_width)
    k_rows = k_projected.reshape(seq_len, local_key_width)
    v_rows = v_projected.reshape(seq_len, local_value_width)
    a_rows = a.reshape(seq_len, value_heads_per_core)
    b_rows = b.reshape(seq_len, value_heads_per_core)

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(
        attn["a_log"], attn["dt_bias"], core_id, banks=layer_banks
    )
    a_log_local = a_log_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    dt_bias_local = dt_bias_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)

    slot_banks = frozenset(
        (stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name
        for name in GDN_SLOT_FIELDS
        if name in stage[1]
    )
    mamba_slots_ocm = load_tile(mamba_slots) if mamba_slots.memory_type == ax.MemoryType.DDR else mamba_slots
    req_stop = load_tile(request_count) if request_count.memory_type == ax.MemoryType.DDR else request_count
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    one = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)

    y_all = ax.dsl.zeros((seq_len, local_value_width), dtype=x.dtype)
    use_direct_step = os.environ.get("AXDSL_GDN_DIRECT_STEP", "1") != "0"
    early_state = os.environ.get("AXDSL_B16_GDN_EARLY_STATE", "1") != "0"
    gdn_unroll = int(os.environ.get("AXDSL_B16_GDN_UNROLL", "1"))

    # Stage 2: Symmetric per-request Conv1D + Direct-State Pure-FP32 GDN loop strictly bounded by request_count.
    # Only y_buf is carried (1 mutable carry -> safe & clean even at odd active_slots!).
    def req_body(req_idx, y_buf):
        slot = gather_rows(mamba_slots_ocm, req_idx, dim=0)
        (_, req_attn, _), req_banks = _slot_block_layer(
            stage,
            block_index,
            input_banks,
            slot_index=slot,
            slot_banks=slot_banks,
            slot_blocks=slot_blocks,
        )
        if early_state:
            st = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
                value_heads_per_core, key_dim, value_dim
            )
        qr = ax.dsl.index_select(q_rows, req_idx, dim=0).reshape(1, 1, local_key_width)
        kr = ax.dsl.index_select(k_rows, req_idx, dim=0).reshape(1, 1, local_key_width)
        vr = ax.dsl.index_select(v_rows, req_idx, dim=0).reshape(1, 1, local_value_width)
        ar = ax.dsl.index_select(a_rows, req_idx, dim=0).reshape(value_heads_per_core, 1, 1)
        br = ax.dsl.index_select(b_rows, req_idx, dim=0).reshape(value_heads_per_core, 1, 1)

        qc, _ = stateful_causal_depthwise_conv1d_silu(
            qr,
            req_attn["w_q_conv"][slice_key, :],
            req_attn["q_conv_state_in"][:, :, slice_key],
            req_attn["q_conv_state_in"][:, :, slice_key],
            conv_size,
            "gdn_b16_q",
            banks=req_banks,
        )
        kc, _ = stateful_causal_depthwise_conv1d_silu(
            kr,
            req_attn["w_k_conv"][slice_key, :],
            req_attn["k_conv_state_in"][:, :, slice_key],
            req_attn["k_conv_state_in"][:, :, slice_key],
            conv_size,
            "gdn_b16_k",
            banks=req_banks,
        )
        vc, _ = stateful_causal_depthwise_conv1d_silu(
            vr,
            req_attn["w_v_conv"][slice_value, :],
            req_attn["v_conv_state_in"][:, :, slice_value],
            req_attn["v_conv_state_in"][:, :, slice_value],
            conv_size,
            "gdn_b16_v",
            banks=req_banks,
        )

        q_tok = l2norm_lastdim_fmr16(
            qc.reshape(1, 1, key_heads_per_core, key_dim),
            scale=key_dim**-0.5,
            output_dtype=x.dtype,
        )
        k_tok = l2norm_lastdim_fmr16(kc.reshape(1, 1, key_heads_per_core, key_dim), output_dtype=x.dtype)
        q_tok = ax.dsl.expand(
            q_tok.reshape(key_heads_per_core, 1, key_dim),
            shape=(key_heads_per_core, value_heads_per_key, key_dim),
        ).reshape(value_heads_per_core, 1, key_dim)
        k_tok = ax.dsl.expand(
            k_tok.reshape(key_heads_per_core, 1, key_dim),
            shape=(key_heads_per_core, value_heads_per_key, key_dim),
        ).reshape(value_heads_per_core, 1, key_dim)

        g_tok, beta_tok = gdn_gate(ar, br, a_log_local, dt_bias_local)
        if not early_state:
            st = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
                value_heads_per_core, key_dim, value_dim
            )
        step_fn = gdn_direct_step_fp32 if use_direct_step else gdn_recurrent_step
        yr, next_st = step_fn(
            q_tok,
            k_tok,
            vc.reshape(value_heads_per_core, 1, value_dim),
            g_tok,
            beta_tok,
            st,
            x.dtype,
        )
        store_tile(
            next_st.reshape(1, value_heads_per_core, key_dim, value_dim),
            r=req_attn["state_in"][:, slice_value_head, :, :],
            banks=req_banks,
        )
        ax.dsl.select_scatter(yr.reshape(1, local_value_width), req_idx, dim=0, r=y_buf)
        return (y_buf,)

    (y_all,) = ax.dsl.range(
        ax.dsl.zeros((1,), dtype=ax.int32),
        zero,
        req_stop,
        one,
        req_body,
        y_all,
        unroll_factor=gdn_unroll,
    )

    # Stage 3: Batch-wide once Gated RMSNorm + barrier-overlapped w_o tile-0 prefetch + residual store.
    core_outputs = y_all.reshape(batch, seq_len, value_heads_per_core, value_dim)
    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim)
    normed = gdn_rmsnorm_fmr16(core_outputs, o_norm_scale, eps=o_norm_eps, output_dtype=ax.fp32)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype)

    w_o = attn["w_o"]
    w_o_scale = attn.get("w_o_scale")
    w_o_scale2 = attn.get("w_o_scale2")
    if is_nvfp4_weight(w_o) and w_o_scale is not None:
        total_v = local_value_width * core_num
        normed_sh = (
            shared_normed
            if shared_normed is not None and shared_normed.shape == (seq_len, total_v)
            else ax.dsl.create_tensor((seq_len, total_v), x.dtype, ax.MemoryType.SHARED_OCM, name="gdnb16_nsh")
        )
        ax.dsl.move(normed.reshape(seq_len, local_value_width), r=normed_sh[:, slice_value])
        axd.pub(normed_sh)
        s2 = None if w_o_scale2 is None else load_tile(w_o_scale2, banks=layer_banks)
        prefetch_wo = os.environ.get("AXDSL_B16_WO_PREFETCH", "1") != "0"
        wt0, st0 = None, None
        if prefetch_wo:
            hpc = hidden // core_num
            t0_sl = slice(core_id * hpc, core_id * hpc + min(256, hpc))
            wt0 = load_tile(w_o[t0_sl, :], banks=layer_banks)
            st0 = load_tile(w_o_scale[t0_sl, :], banks=layer_banks)
        axd.sub(normed_sh)
        _oproj_shared_nvfp4_prefetched(
            normed_sh,
            w_o, w_o_scale, w_o_scale2,
            pre_attn, output, core_id, core_num,
            banks=layer_banks, tag="gdnb16_o",
            s2_preloaded=s2, wt0_preloaded=wt0, st0_preloaded=st0, oc_tile=256,
        )
    else:
        store_row_parallel_o_proj_residual_nmc(
            normed.reshape(batch * seq_len, local_value_width),
            w_o, w_o_scale, w_o_scale2,
            pre_attn, output, residual_out,
            slice_value, core_id, core_num,
            name_prefix="gdn_b16",
            ic_tile=512 if is_nvfp4_weight(w_o) else None,
            banks=layer_banks,
        )


def flash_attn_batch_decode_b16_impl(
    x,
    *,
    position_ids,
    request_count,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    paged_kv_cache,
    attn,
    output,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    block_tag="",
    paged_kv_caches=None,
    block_index=None,
    shared_pre=None,
    shared_q=None,
):
    """Multi-request 1-token-per-request FP8 GQA for B=16 with 4-Core Parallel K/V + Slot-Parallel Attention."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch_size, query_len, hidden_dim = x.shape
    assert batch_size == 1 and query_len in (8, 16) and query_len % core_count == 0
    kv_ref = paged_kv_caches[0] if paged_kv_caches is not None else paged_kv_cache
    head_dim = kv_ref.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    w_q = attn["w_q"]
    w_k = attn["w_k"]
    w_v = attn["w_v"]
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim
    has_mrope = len(position_ids.shape) == 2

    shared_kv_projection = kv_head_count < core_count
    if shared_kv_projection:
        kv_heads_per_core = 1
        kv_head_start = core_id // (core_count // kv_head_count)
        pair_rank = core_id % (core_count // kv_head_count)
        q_head_start, q_heads_per_core = _shared_kv_query_head_range(core_id, q_head_count, kv_head_count, core_count)
    else:
        q_heads_per_core = q_head_count // core_count
        q_head_start = core_id * q_heads_per_core
        kv_heads_per_core = kv_head_count // core_count
        kv_head_start = core_id * kv_heads_per_core
        pair_rank = 0

    query_rows_per_core = query_len // core_count
    query_row_slice = (
        slice(None),
        slice(core_id * query_rows_per_core, (core_id + 1) * query_rows_per_core),
        slice(None),
    )

    # Stage 1: Batch-wide once FMR16 RMSNorm + Q/Gate/K/V NVFP4 projections + QK-Norm + M-RoPE.
    shared_output, shared_x_scaled, shared_x_rms, is_rstd = prepare_shared_projection_input_fmr16(
        x, attn["w_norm_attn"], query_row_slice, output, banks=banks,
        tag=f"b16_gqa_in{block_tag}", shared_out_buf=shared_pre,
    )
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        (q_head_start + q_heads_per_core) * q_gate_row_factor * head_dim,
    )
    kv_dim_slice = slice(kv_head_start * head_dim, (kv_head_start + kv_heads_per_core) * head_dim)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks)
    k_norm_w = load_tile(attn["w_norm_k"], banks=banks)
    pos_ocm = load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    indptr_ocm = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    indices_ocm = load_tile(indices, banks=banks) if indices.memory_type == ax.MemoryType.DDR else indices
    vlen_ocm = load_tile(valid_kv_len, banks=banks) if valid_kv_len.memory_type == ax.MemoryType.DDR else valid_kv_len
    req_stop = load_tile(request_count) if request_count.memory_type == ax.MemoryType.DDR else request_count
    cloc_ocm = load_tile(cache_location, banks=banks) if cache_location.memory_type == ax.MemoryType.DDR else cache_location

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, query_len,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )

    projected_q_gate = project_component(
        shared_x_scaled, shared_x_rms, w_q,
        attn.get("w_scale_q"), attn.get("w_scale2_q"),
        q_gate_dim_slice.start, q_gate_dim_slice.stop - q_gate_dim_slice.start,
        query_len, "q_gate" if attn_output_gate else "q",
        banks=banks, is_rstd=is_rstd,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    normalized_q = attn_rmsnorm_fmr16(projected_q, q_norm_w)
    q = ax.dsl.create_tensor(normalized_q.shape, dtype=ax.bf16, name=f"b16_q{block_tag}")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)

    q_sh_flat = (
        shared_q
        if shared_q is not None and shared_q.shape == (query_len, q_head_count * head_dim)
        else ax.dsl.create_tensor((query_len, q_head_count * head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_sp_q{block_tag}")
    )
    k_sh = ax.dsl.create_tensor((query_len, kv_head_count, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_sp_k{block_tag}")
    v_sh = ax.dsl.create_tensor((query_len, kv_head_count, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_sp_v{block_tag}")
    q_flat_sl = slice(q_head_start * head_dim, (q_head_start + q_heads_per_core) * head_dim)
    ax.dsl.move(q.reshape(query_len, q_heads_per_core * head_dim), r=q_sh_flat[:, q_flat_sl])

    # 4-Core Parallel K/V projection (Core 0: K0, Core 1: V0, Core 2: K1, Core 3: V1 — zero idle cores!)
    kv_4core_par = shared_kv_projection and (core_count // kv_head_count == 2)
    k_priv = None
    v_priv = None
    if kv_4core_par:
        if pair_rank == 0:
            proj_k_loc = project_component(
                shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
                kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "k",
                banks=banks, is_rstd=is_rstd,
            ).reshape(query_len, kv_heads_per_core, head_dim)
            norm_k_loc = attn_rmsnorm_fmr16(proj_k_loc, k_norm_w)
            k_priv = ax.dsl.create_tensor(proj_k_loc.shape, dtype=ax.bf16, name=f"b16_k_sp{block_tag}")
            rope_impl(norm_k_loc, rope_cos, rope_sin, r=k_priv, rotary_dim=rotary_dim, banks=banks)
            ax.dsl.move(k_priv, r=k_sh[:, kv_head_start : kv_head_start + kv_heads_per_core, :])
        else:
            v_priv = project_component(
                shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
                kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "v",
                banks=banks, is_rstd=is_rstd,
            ).reshape(query_len, kv_heads_per_core, head_dim)
            ax.dsl.move(v_priv, r=v_sh[:, kv_head_start : kv_head_start + kv_heads_per_core, :])
    elif not shared_kv_projection or pair_rank == 0:
        proj_k_loc = project_component(
            shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "k",
            banks=banks, is_rstd=is_rstd,
        ).reshape(query_len, kv_heads_per_core, head_dim)
        v_priv = project_component(
            shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "v",
            banks=banks, is_rstd=is_rstd,
        ).reshape(query_len, kv_heads_per_core, head_dim)
        norm_k_loc = attn_rmsnorm_fmr16(proj_k_loc, k_norm_w)
        k_priv = ax.dsl.create_tensor(proj_k_loc.shape, dtype=ax.bf16, name=f"b16_k_sp{block_tag}")
        rope_impl(norm_k_loc, rope_cos, rope_sin, r=k_priv, rotary_dim=rotary_dim, banks=banks)
        ax.dsl.move(k_priv, r=k_sh[:, kv_head_start : kv_head_start + kv_heads_per_core, :])
        ax.dsl.move(v_priv, r=v_sh[:, kv_head_start : kv_head_start + kv_heads_per_core, :])

    if gate is not None:
        gate_sig = ax.dsl.sigmoid(gate, output_dtype=x.dtype)
        gate_sh = ax.dsl.create_tensor((query_len, q_head_count, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"b16_sp_g{block_tag}")
        ax.dsl.move(gate_sig, r=gate_sh[:, q_head_start : q_head_start + q_heads_per_core, :])
        axd.pub(q_sh_flat); axd.pub(k_sh); axd.pub(v_sh); axd.pub(gate_sh)
        axd.sub(q_sh_flat); axd.sub(k_sh); axd.sub(v_sh); axd.sub(gate_sh)
    else:
        gate_sh = None
        axd.pub(q_sh_flat); axd.pub(k_sh); axd.pub(v_sh)
        axd.sub(q_sh_flat); axd.sub(k_sh); axd.sub(v_sh)

    # Stage 2: Slot-Parallel FP8 Full Attention (Core c owns slots {c, c+4, c+8, c+12}, ZERO barriers inside!).
    # MANDATORY Playbook Rule #7: page_unroll=1 on 6-carry dynamic page loop!
    num_passes = query_len // core_count
    sp_unroll = int(os.environ.get("AXDSL_B16_ATTN_SP_UNROLL", "1"))
    burst_toks = int(os.environ.get("AXDSL_B16_KV_BURST_TOKS", "32"))

    q_my, k_my, v_my, g_my = [], [], [], []
    p_starts, p_counts_eff, vlens, act_bfs = [], [], [], []
    for pass_i in range(num_passes):
        s = core_id + pass_i * core_count
        qm = ax.dsl.create_tensor((q_head_count, head_dim), ax.bf16, name=f"b16_sp_qm{pass_i}{block_tag}")
        km = ax.dsl.create_tensor((kv_head_count, head_dim), ax.bf16, name=f"b16_sp_km{pass_i}{block_tag}")
        vm = ax.dsl.create_tensor((kv_head_count, head_dim), ax.bf16, name=f"b16_sp_vm{pass_i}{block_tag}")
        ax.dsl.move(q_sh_flat[s : s + 1, :], r=qm.reshape(1, q_head_count * head_dim))
        ax.dsl.move(k_sh[s : s + 1].reshape(kv_head_count, head_dim), r=km)
        ax.dsl.move(v_sh[s : s + 1].reshape(kv_head_count, head_dim), r=vm)
        q_my.append(qm); k_my.append(km); v_my.append(vm)
        if gate_sh is not None:
            gm = ax.dsl.create_tensor((1, q_head_count * head_dim), x.dtype, name=f"b16_sp_gm{pass_i}{block_tag}")
            ax.dsl.move(gate_sh[s : s + 1].reshape(1, q_head_count * head_dim), r=gm)
            g_my.append(gm)
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_next = ax.dsl.full((1,), ax.int32, s + 1)
        is_act = ax.dsl.clip(ax.dsl.sub(req_stop, s_i, output_dtype=ax.int32), min=0, max=1)
        ps = ax.dsl.index_select(indptr_ocm, s_i, dim=0)
        pe = ax.dsl.index_select(indptr_ocm, s_next, dim=0)
        pc = ax.dsl.mul(ax.dsl.sub(pe, ps, output_dtype=ax.int32), is_act, output_dtype=ax.int32)
        vl = ax.dsl.index_select(vlen_ocm, s_i, dim=0)
        p_starts.append(ps); p_counts_eff.append(pc); vlens.append(vl)
        act_bfs.append(ax.dsl.cast(is_act, dtype=x.dtype).reshape(1, 1))

    if paged_kv_caches is not None and block_index is not None:
        att_my = [
            ax.dsl.create_tensor((1, q_head_count * head_dim), x.dtype, name=f"b16_sp_attm{pass_i}")
            for pass_i in range(num_passes)
        ]

        def _make_attn_case(kv_c, bi):
            def _case(*args):
                for pass_i in range(num_passes):
                    att_s = paged_decode_attn_slotpar(
                        q_my[pass_i], k_my[pass_i], v_my[pass_i],
                        kv_c, indices_ocm, p_starts[pass_i], p_counts_eff[pass_i], vlens[pass_i],
                        sp_unroll, burst_toks, tag=f"b16sp_b{bi}_p{pass_i}",
                    )
                    if gate_sh is not None:
                        att_s = ax.dsl.mul(att_s, g_my[pass_i], output_dtype=x.dtype)
                    ax.dsl.mul(att_s, act_bfs[pass_i], output_dtype=x.dtype, r=att_my[pass_i])
                return tuple(att_my)
            return _case

        sw_ops = [*q_my, *k_my, *v_my, *g_my, indices_ocm, *p_starts, *p_counts_eff, *vlens, *act_bfs, *att_my]
        ax.dsl.switch(
            block_index,
            {bi: _make_attn_case(kv_c, bi) for bi, kv_c in enumerate(paged_kv_caches)},
            *sw_ops,
        )
    else:
        att_my = []
        for pass_i in range(num_passes):
            att_s = paged_decode_attn_slotpar(
                q_my[pass_i], k_my[pass_i], v_my[pass_i],
                paged_kv_cache, indices_ocm, p_starts[pass_i], p_counts_eff[pass_i], vlens[pass_i],
                sp_unroll, burst_toks, tag=f"b16sp_p{pass_i}{block_tag}", banks=banks,
            )
            if gate_sh is not None:
                att_s = ax.dsl.mul(att_s, g_my[pass_i], output_dtype=x.dtype)
            att_my.append(ax.dsl.mul(att_s, act_bfs[pass_i], output_dtype=x.dtype))

    # Same-Block pub/sub (Playbook Rule #5): move ALL owned slot outputs right before pub/sub,
    # overlapping w_o tile-0 load between pub and sub!
    attn_sh = ax.dsl.create_tensor((query_len, q_head_count * head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"b16_sp_att{block_tag}")
    for pass_i in range(num_passes):
        s = core_id + pass_i * core_count
        ax.dsl.move(att_my[pass_i], r=attn_sh[s : s + 1, :])
    axd.pub(attn_sh)
    s2_o = None if attn.get("w_scale2_o") is None else load_tile(attn["w_scale2_o"], banks=banks)
    prefetch_wo = os.environ.get("AXDSL_B16_WO_PREFETCH", "1") != "0"
    wt0_o, st0_o = None, None
    if prefetch_wo:
        hpc = hidden_dim // core_count
        t0_sl = slice(core_id * hpc, core_id * hpc + min(256, hpc))
        wt0_o = load_tile(attn["w_o"][t0_sl, :], banks=banks)
        st0_o = None if attn.get("w_scale_o") is None else load_tile(attn["w_scale_o"][t0_sl, :], banks=banks)
    axd.sub(attn_sh)

    # Stage 3: Post-barrier 4-core parallel FP8 KV scatter (zero read-write hazard, zero inactive-slot writes!)
    attn_done_zero = ax.dsl.clip(
        ax.dsl.cast(ax.dsl.clip(attn_sh[0:1, 0:1], min=0.0, max=0.0), dtype=ax.int32),
        min=0, max=0,
    )
    cache_loc_ordered = ax.dsl.add(cloc_ocm, attn_done_zero, output_dtype=ax.int32)
    if paged_kv_caches is not None and block_index is not None:
        sc_dummy = ax.dsl.zeros((1,), ax.int32)

        def _make_scatter_case(kv_c):
            def _case(*args):
                if kv_4core_par:
                    if pair_rank == 0:
                        store_paged_kv(k_priv, kv_c, cache_loc_ordered, 0, kv_head_start, banks=None, valid_tokens=req_stop)
                    else:
                        store_paged_kv(v_priv, kv_c, cache_loc_ordered, 1, kv_head_start, banks=None, valid_tokens=req_stop)
                elif not shared_kv_projection or pair_rank == 0:
                    store_paged_kv(k_priv, kv_c, cache_loc_ordered, 0, kv_head_start, banks=None, valid_tokens=req_stop)
                    store_paged_kv(v_priv, kv_c, cache_loc_ordered, 1, kv_head_start, banks=None, valid_tokens=req_stop)
                return (sc_dummy,)
            return _case

        sc_ops = [sc_dummy, cache_loc_ordered, req_stop]
        if k_priv is not None:
            sc_ops.append(k_priv)
        if v_priv is not None:
            sc_ops.append(v_priv)
        ax.dsl.switch(
            block_index,
            {bi: _make_scatter_case(kv_c) for bi, kv_c in enumerate(paged_kv_caches)},
            *sc_ops,
        )
    else:
        if kv_4core_par:
            if pair_rank == 0:
                store_paged_kv(k_priv, paged_kv_cache, cache_loc_ordered, 0, kv_head_start, banks=banks, valid_tokens=req_stop)
            else:
                store_paged_kv(v_priv, paged_kv_cache, cache_loc_ordered, 1, kv_head_start, banks=banks, valid_tokens=req_stop)
        elif not shared_kv_projection or pair_rank == 0:
            store_paged_kv(k_priv, paged_kv_cache, cache_loc_ordered, 0, kv_head_start, banks=banks, valid_tokens=req_stop)
            store_paged_kv(v_priv, paged_kv_cache, cache_loc_ordered, 1, kv_head_start, banks=banks, valid_tokens=req_stop)

    # Contiguous full-IC NVFP4 w_o + residual store to output.
    _oproj_shared_nvfp4_prefetched(
        attn_sh,
        attn["w_o"], attn.get("w_scale_o"), attn.get("w_scale2_o"),
        shared_output, output, core_id, core_count,
        banks=banks, tag=f"b16_gqao{block_tag}",
        s2_preloaded=s2_o, wt0_preloaded=wt0_o, st0_preloaded=st0_o, oc_tile=256,
    )


@ax.builder(run_mode=RUN_MODE)
def batch_decode_qwen36_b16_s16(
    # Runtime batch inputs (B=16, 1 token per concurrent request; exact b8 ABI scaled 8 -> 16).
    x,
    *,
    position_ids,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    # Slot-major GDN state pools: [MAX_SLOTS * 30, 1, ...] (reused zero-copy with b8/verify!).
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    b1_attn_state_in=None,
    b1_attn_q_conv_state_in=None,
    b1_attn_k_conv_state_in=None,
    b1_attn_v_conv_state_in=None,
    b2_attn_state_in=None,
    b2_attn_q_conv_state_in=None,
    b2_attn_k_conv_state_in=None,
    b2_attn_v_conv_state_in=None,
    # Split FP8 KV pools (10 full-attention layers, matching official 256K package & b8).
    kv_pool=None,
    b3_kv0=None, b3_kv1=None, b3_kv2=None, b3_kv3=None, b3_kv4=None,
    b3_kv5=None, b3_kv6=None, b3_kv7=None, b3_kv8=None, b3_kv9=None,
    # 184 identical weight banks (shared zero-copy with decode/prefill/batch8/verify_dflash!).
    b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route,
    b0_moe_shared_expert_gate,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate,
    b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b1_attn_input_norm_w,
    b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2,
    b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2,
    b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route,
    b1_moe_shared_expert_gate,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate,
    b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b2_attn_input_norm_w,
    b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2,
    b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2,
    b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route,
    b2_moe_shared_expert_gate,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate,
    b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b3_attn_w_norm_attn,
    b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q=None,
    b3_attn_w_norm_q=None,
    b3_attn_w_k=None, b3_attn_w_scale_k=None, b3_attn_w_scale2_k=None, b3_attn_w_zeropoint_k=None,
    b3_attn_w_norm_k=None,
    b3_attn_w_v=None, b3_attn_w_scale_v=None, b3_attn_w_scale2_v=None, b3_attn_w_zeropoint_v=None,
    b3_attn_w_o=None, b3_attn_w_scale_o=None, b3_attn_w_scale2_o=None, b3_attn_w_zeropoint_o=None,
    b3_attn_cos=None, b3_attn_sin=None, b3_attn_cos_sin_cache=None,
    b3_moe_input_norm_w=None, b3_moe_w_route=None, b3_moe_w_scale_route=None, b3_moe_w_scale2_route=None,
    b3_moe_shared_expert_gate=None,
    b3_moe_w_gate=None, b3_moe_w_scale_gate=None, b3_moe_w_scale2_gate=None,
    b3_moe_w_down=None, b3_moe_w_scale_down=None, b3_moe_w_scale2_down=None,
    b3_moe_w_shared_expert_mlp_gate=None, b3_moe_w_scale_shared_expert_mlp_gate=None, b3_moe_w_scale2_shared_expert_mlp_gate=None,
    b3_moe_w_shared_expert_mlp_up=None, b3_moe_w_scale_shared_expert_mlp_up=None, b3_moe_w_scale2_shared_expert_mlp_up=None,
    b3_moe_w_shared_expert_mlp_down=None, b3_moe_w_scale_shared_expert_mlp_down=None, b3_moe_w_scale2_shared_expert_mlp_down=None,
    # Ping-pong DDR workspace [16, 2048] BF16.
    output,
    # Static compile-time layout config.
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (8, 16) and hidden_size % cores == 0

    b3_kvs = [v for v in (b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9) if v is not None]
    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    banks = dict(weights)
    if kv_pool is not None:
        banks["kv_pool"] = kv_pool
    input_banks = {value.name: value for value in banks.values()}
    stages = block_stages(layout, banks)
    blocks = stages[0][2]["input_norm_w"].shape[0]

    moe_mode = os.environ.get("AXDSL_B16_MOE_MODE", "verify_opt")
    moe_unroll = int(os.environ.get("AXDSL_B16_MOE_UNROLL", "2"))

    def block_body(block, kv_override=None, kv_switch_list=None, block_tag=""):
        hoist_shocm = os.environ.get("AXDSL_HOIST_SHOCM", "1") != "0"
        (_, _attn0, _mlp0), _ = block_layer(stages[0], block, input_banks)
        sh_attn_pre = (
            ax.dsl.create_tensor((1, rows, hidden_size), x.dtype, ax.MemoryType.SHARED_OCM, name=f"b16_sh_pre{block_tag}")
            if hoist_shocm
            else None
        )
        gdn_v_total = _attn0["state_in"].shape[1] * _attn0["state_in"].shape[3]
        sh_attn_v = (
            ax.dsl.create_tensor((rows, gdn_v_total), x.dtype, ax.MemoryType.SHARED_OCM, name=f"b16_sh_v{block_tag}")
            if hoist_shocm
            else None
        )
        sh_moe = None
        if hoist_shocm and moe_mode == "verify_opt":
            num_exp = _mlp0["w_route"].shape[0]
            moe_inter = _mlp0["w_down"].shape[-1]
            sh_moe = dict(
                normed=ax.dsl.create_tensor((rows, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_norm{block_tag}"),
                shared_gate=ax.dsl.create_tensor((rows, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_sg{block_tag}"),
                router=ax.dsl.create_tensor((rows, num_exp), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_rt{block_tag}"),
                token_map=ax.dsl.create_tensor((rows, num_exp), ax.uint8, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_tm{block_tag}"),
                weight_map=ax.dsl.create_tensor((rows, num_exp), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_wm{block_tag}"),
                activation=ax.dsl.create_tensor((rows, moe_inter), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_act{block_tag}"),
                reduce_buf=ax.dsl.create_tensor((cores, rows, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"b16_moeo_red{block_tag}"),
            )

        for phase, stage in enumerate(stages):
            (kv, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_batch_decode_b16_impl(
                    x.reshape(1, rows, hidden_size),
                    residual_in=None,
                    request_count=request_count,
                    mamba_slots=mamba_slots,
                    stage=stage,
                    block_index=block,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                    shared_pre=sh_attn_pre,
                    shared_normed=sh_attn_v,
                )
            else:
                kv_use = kv_override if kv_override is not None else kv
                flash_attn_batch_decode_b16_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    request_count=request_count,
                    indptr=indptr,
                    indices=indices,
                    valid_kv_len=valid_kv_len,
                    cache_location=cache_location,
                    paged_kv_cache=kv_use,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    banks=layer_banks,
                    mrope_section=mrope_section,
                    block_tag=block_tag,
                    paged_kv_caches=kv_switch_list,
                    block_index=block,
                    shared_pre=sh_attn_pre,
                    shared_q=sh_attn_v,
                )
            axd.pub(output)
            axd.sub(output)

            if moe_mode == "q36_dense":
                qwen36_compact_moe_layer(
                    output,
                    output_ax=x,
                    top_k=8,
                    num_experts=mlp["w_route"].shape[0],
                    norm_topk_prob=True,
                    add_residual=True,
                    valid_tokens=request_count,
                    banks=layer_banks,
                    mode="dense",
                    m_norm=16,
                    hot_chunk=64,
                    dense_unroll=moe_unroll,
                    acc_dtype=ax.fp32,
                    tag=f"b16_p{phase}{block_tag}",
                    **mlp,
                )
            elif moe_mode == "verify_opt":
                _moe_verify_opt(
                    output,
                    output_ax=x,
                    top_k=8,
                    num_experts=mlp["w_route"].shape[0],
                    norm_topk_prob=True,
                    add_residual=True,
                    valid_tokens=request_count,
                    banks=layer_banks,
                    shared_bufs=sh_moe,
                    **mlp,
                )
            else:
                raise ValueError(f"Unsupported AXDSL_B16_MOE_MODE={moe_mode!r}")
            axd.pub(x)
            axd.sub(x)

    if len(b3_kvs) > 0:
        assert len(b3_kvs) == blocks, f"Expected {blocks} split b3_kv tensors, got {len(b3_kvs)}"
        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        st0 = ax.dsl.zeros((1,), ax.int32)

        def _loop_compact(blk, st):
            block_body(blk, kv_switch_list=b3_kvs)
            return (st,)

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, _loop_compact, st0, unroll_factor=1)
    else:
        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        st0 = ax.dsl.zeros((1,), ax.int32)

        def _loop(blk, st):
            block_body(blk)
            return (st,)

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, _loop, st0, unroll_factor=1)

    return x
