"""Experimental fix for the prefill continuation state-product staging hazard.

Production ``gdn_stable_chunk`` computes ``base_output = q_scaled @ state`` as
the second half of one concatenated BF16 matmul.  In a continuation page
(``state_active=1``), CRUN shows the first output row of that second half
reading an uninitialized OCM accumulator: token 0 of the o-projection output is
nondeterministic while the recurrent state stays exact.  This module installs a
copy of ``gdn_stable_chunk`` that materializes and zeroes the matmul output
tile (``zero_out``) or splits the concatenated matmul in two (``split``).

Only experimental drivers import this module; production behaviour is
unchanged unless ``install`` is called explicitly.
"""

from __future__ import annotations

import importlib
import os

import ml_dtypes
import numpy as np

import axnn.dsl as ax

_gdn_mod = importlib.import_module("sgl_kernel_axera.attention.gdn")
inverse_unit_lower_recursive = _gdn_mod.inverse_unit_lower_recursive
_ORIGINAL = _gdn_mod.gdn_stable_chunk

STATE_PRODUCT_FIX = None


def _exact_inverse_unit_lower(negative_lower, name_prefix):
    """BF16 finite Neumann series ``(I-N)^-1 = I + N + ... + N**(C-1)``.

    Same algorithm as upstream ``qwen_gdn_utils._exact_inverse_unit_lower``:
    log2(C) series updates and power squarings on the CONV MatMul path, in
    place of the FP32 recursive block inverse's TENG mul/sum.  C must be a
    power of two here (the prefill chunk is 32).
    """
    chunk_len = negative_lower.shape[-1]
    assert negative_lower.shape[-2:] == (chunk_len, chunk_len)
    assert chunk_len & (chunk_len - 1) == 0
    identity = ax.dsl.from_numpy(
        np.eye(chunk_len, dtype=np.float32).astype(ml_dtypes.bfloat16),
        prefix=f"{name_prefix}_identity",
    )
    series = identity
    power = negative_lower
    span = 1
    while span < chunk_len:
        series = ax.dsl.add(
            series,
            ax.dsl.matmul(power, series, output_dtype=negative_lower.dtype),
            output_dtype=negative_lower.dtype,
        )
        span *= 2
        if span < chunk_len:
            power = ax.dsl.matmul(
                power, power, output_dtype=negative_lower.dtype,
            )
    return series


def gdn_stable_chunk_patched(
    q_scaled,
    k_tile,
    v_tile,
    beta,
    state,
    prefix_g,
    exp_prefix_g,
    name_prefix,
    lower_mask=None,
    negative_strict_lower_mask=None,
    prepared_solver=None,
    skip_state_output=False,
):
    head_count, chunk_len, value_dim = v_tile.shape
    key_dim = k_tile.shape[-1]
    assert q_scaled.shape == k_tile.shape == (head_count, chunk_len, key_dim)
    assert state.shape == (head_count, key_dim, value_dim)
    assert beta.shape == prefix_g.shape == exp_prefix_g.shape == (
        head_count, chunk_len, 1,
    )
    if prepared_solver is None:
        gate_difference = ax.dsl.sub(
            prefix_g,
            prefix_g.reshape(*prefix_g.shape[:-2], 1, chunk_len),
            output_dtype=ax.fp32,
        )
        gate_difference = ax.dsl.mul(
            gate_difference, lower_mask, output_dtype=ax.fp32,
        )
        decay = ax.dsl.exp(gate_difference, output_dtype=ax.fp32)
        decay = ax.dsl.mul(decay, lower_mask, output_dtype=ax.fp32)
    else:
        inverse, decay = prepared_solver

    solver = os.environ.get("Q38_R43_SOLVER", "fp32")
    if solver == "neumann":
        k_beta = ax.dsl.mul(k_tile, beta, output_dtype=k_tile.dtype)
    else:
        k_beta = ax.dsl.mul(k_tile, beta, output_dtype=ax.fp32)
    if prepared_solver is None:
        if solver == "neumann":
            lower = ax.dsl.matmul(
                k_beta, k_tile, transposed=True, output_dtype=v_tile.dtype,
            )
            lower = ax.dsl.mul(lower, decay, output_dtype=lower.dtype)
            negative_lower = ax.dsl.mul(
                lower, negative_strict_lower_mask, output_dtype=lower.dtype,
            )
            inverse = _exact_inverse_unit_lower(
                negative_lower, f"{name_prefix}_solve",
            )
        else:
            lower = ax.dsl.matmul(
                k_tile, k_tile, transposed=True, output_dtype=ax.fp32,
            )
            lower = ax.dsl.mul(lower, beta, output_dtype=ax.fp32)
            lower = ax.dsl.mul(lower, decay, output_dtype=ax.fp32)
            negative_lower = ax.dsl.mul(
                lower, negative_strict_lower_mask, output_dtype=ax.fp32,
            )
            inverse = ax.dsl.cast(
                inverse_unit_lower_recursive(
                    negative_lower, f"{name_prefix}_solve",
                ),
                dtype=v_tile.dtype,
            )

    solver_values = ax.dsl.concat(
        ax.dsl.mul(v_tile, beta, output_dtype=v_tile.dtype),
        ax.dsl.mul(k_beta, exp_prefix_g, output_dtype=k_tile.dtype),
        dim=-1,
    )
    transformed = ax.dsl.matmul(
        inverse, solver_values, output_dtype=v_tile.dtype,
    )
    transformed_v = transformed[..., :value_dim]
    transformed_k = transformed[..., value_dim:]

    deferred_base_output = False
    if skip_state_output:
        v_new = transformed_v
        base_output = None
    else:
        state_compute = ax.dsl.cast(state, dtype=ax.bf16)
        split_here = STATE_PRODUCT_FIX in (
            "split", "split_zero", "split_early", "split_copy",
        ) or (
            STATE_PRODUCT_FIX == "split_first"
            and name_prefix.endswith("_c0")
        )
        if split_here:
            if STATE_PRODUCT_FIX == "split_early":
                v_from_state = ax.dsl.matmul(
                    transformed_k, state_compute, output_dtype=ax.fp32,
                )
                q_for_state = q_scaled
                if STATE_PRODUCT_FIX == "split_copy":
                    q_for_state = ax.dsl.create_tensor(
                        q_scaled.shape, q_scaled.dtype,
                        name=f"{name_prefix}_q_scaled_for_state",
                    )
                    ax.dsl.move(q_scaled, r=q_for_state)
                base_output = ax.dsl.matmul(
                    q_for_state, state_compute, output_dtype=ax.fp32,
                )
            elif STATE_PRODUCT_FIX == "split_zero":
                v_shape = (head_count, chunk_len, value_dim)
                v_from_state = ax.dsl.create_tensor(
                    v_shape, ax.fp32,
                    name=f"{name_prefix}_v_from_state_zeroed",
                )
                ax.dsl.move(
                    ax.dsl.zeros(v_shape, ax.fp32), r=v_from_state,
                )
                ax.dsl.matmul(
                    transformed_k, state_compute, output_dtype=ax.fp32,
                    r=v_from_state,
                )
            else:
                v_from_state = ax.dsl.matmul(
                    transformed_k, state_compute, output_dtype=ax.fp32,
                )
            # Keep the state product alive only until the next add.  In the FP8
            # GDN graph this tensor spans several later matmuls and the OCM
            # allocation is reused on a subset of token rows.
            if STATE_PRODUCT_FIX not in ("split_early", "split_copy"):
                base_output = None
                deferred_base_output = True
        else:
            queries = ax.dsl.concat(transformed_k, q_scaled, dim=-2)
            if STATE_PRODUCT_FIX == "zero_out":
                shape = (head_count, 2 * chunk_len, value_dim)
                state_products = ax.dsl.create_tensor(
                    shape, ax.fp32,
                    name=f"{name_prefix}_state_products_zeroed",
                )
                ax.dsl.move(
                    ax.dsl.zeros(shape, ax.fp32), r=state_products,
                )
                ax.dsl.matmul(
                    queries, state_compute, output_dtype=ax.fp32,
                    r=state_products,
                )
            else:
                state_products = ax.dsl.matmul(
                    queries, state_compute, output_dtype=ax.fp32,
                )
            v_from_state = state_products[..., :chunk_len, :]
            base_output = state_products[..., chunk_len:, :]
        v_new = ax.dsl.sub(
            transformed_v, v_from_state, output_dtype=ax.fp32,
        )

    read_weight = ax.dsl.matmul(
        q_scaled, k_tile, transposed=True, output_dtype=ax.fp32,
    )
    read_weight = ax.dsl.mul(read_weight, decay, output_dtype=v_tile.dtype)
    output_delta = ax.dsl.matmul(
        read_weight, ax.dsl.cast(v_new, dtype=v_tile.dtype),
        output_dtype=ax.fp32,
    )
    if deferred_base_output:
        state_compute = ax.dsl.cast(state, dtype=ax.bf16)
        if STATE_PRODUCT_FIX == "split_zero":
            base_shape = (head_count, chunk_len, value_dim)
            base_output = ax.dsl.create_tensor(
                base_shape, ax.fp32,
                name=f"{name_prefix}_base_output_zeroed",
            )
            ax.dsl.move(
                ax.dsl.zeros(base_shape, ax.fp32), r=base_output,
            )
            ax.dsl.matmul(
                q_scaled, state_compute, output_dtype=ax.fp32,
                r=base_output,
            )
        else:
            base_output = ax.dsl.matmul(
                q_scaled, state_compute, output_dtype=ax.fp32,
            )
    if base_output is not None:
        base_output = ax.dsl.mul(
            base_output, exp_prefix_g, output_dtype=ax.fp32,
        )
    if base_output is None:
        output_tile = ax.dsl.cast(output_delta, dtype=v_tile.dtype)
    else:
        output_tile = ax.dsl.add(
            base_output, output_delta, output_dtype=v_tile.dtype,
        )

    final_exp_prefix_g = exp_prefix_g[..., chunk_len - 1 : chunk_len, :]
    final_decay = decay[..., chunk_len - 1 : chunk_len, :].reshape(
        *decay.shape[:-2], chunk_len, 1,
    )
    if skip_state_output:
        state_decay = ax.dsl.zeros(state.shape, ax.fp32)
    else:
        state_decay = ax.dsl.mul(
            final_exp_prefix_g, state, output_dtype=ax.fp32,
        )
    update_value = ax.dsl.mul(
        v_new, final_decay, output_dtype=v_tile.dtype,
    )
    if os.environ.get("Q38_R43_STATE_ACC") == "1":
        # Let the MatMul NMC accumulate the update into the decayed state,
        # removing one full [H,K,V] FP32 materialization and add per chunk.
        ax.dsl.matmul(
            ax.dsl.transpose(k_tile, perm=(0, 2, 1)),
            update_value,
            output_dtype=ax.fp32,
            r=state_decay,
            output_add_assign=True,
        )
    else:
        state_update = ax.dsl.matmul(
            ax.dsl.transpose(k_tile, perm=(0, 2, 1)),
            update_value,
            output_dtype=ax.fp32,
        )
        state_decay = ax.dsl.add(
            state_decay, state_update, output_dtype=ax.fp32,
        )
    return output_tile, state_decay


def install(kind=None):
    global STATE_PRODUCT_FIX
    if kind not in (None, "zero_out", "split", "split_zero", "split_early",
                    "split_copy", "split_first"):
        raise ValueError(kind)
    STATE_PRODUCT_FIX = kind
    _gdn_mod.gdn_stable_chunk = gdn_stable_chunk_patched


def uninstall():
    global STATE_PRODUCT_FIX
    STATE_PRODUCT_FIX = None
    _gdn_mod.gdn_stable_chunk = _ORIGINAL
