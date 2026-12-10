# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyRun / CRUN numeric tests for the Sol-H3-VAE kernels (FP16 stream).

Each test compares kernel launches against the independent FP32/int8 PyTorch
oracle in ``reference.py`` (block-major rows, local windows with Swin shift,
global rows, window-local rope, per-block finalization with 3-frame trim).
The stream is FP16 (the Sol checkpoint diverges in bf16); tolerances follow
the stock video VAE tests — FP16 GEMM inputs, FP16 attention scores, and one
FP16 round per FP32 fragment. The ``int8`` variants additionally match the
ConvRot per-token activation quantization exactly.
"""
import numpy as np
import pytest
import torch

import axnn.dsl as ax

from ..runner import MiniMaxH3SolVAERunner
from ..vit_attn_proj import minimax_h3_sol_attn_proj
from ..vit_attn_proj import minimax_h3_sol_attn_proj_int8
from ..vit_attn_proj import minimax_h3_sol_attn_proj_mxfp8
from ..vit_embed import minimax_h3_sol_embed
from ..vit_embed import minimax_h3_sol_embed_globals
from ..vit_ffn import minimax_h3_sol_block_ffn
from ..vit_ffn import minimax_h3_sol_block_ffn_int8
from ..vit_ffn import minimax_h3_sol_block_ffn_mxfp8
from ..vit_final import minimax_h3_sol_final
from ..vit_post_attn import minimax_h3_sol_post_attn
from ..vit_post_attn import minimax_h3_sol_post_attn_int8
from ..vit_post_attn import minimax_h3_sol_post_attn_mxfp8
from ..vit_window_attn import minimax_h3_sol_global_attn
from ..vit_window_attn import minimax_h3_sol_window_attn
from ..workload import CORE_COUNT
from ..workload import HEADS
from ..workload import HEAD_DIM
from ..workload import HIDDEN
from ..workload import LATENT_CHANNELS
from ..workload import PATCH_DIM
from ..workload import REGISTER_TOKENS
from ..workload import SOL_GLOBAL
from ..workload import SOL_RING
from ..geometry import SolGeometry
from . import reference

_SOL_BUILDERS = (
    minimax_h3_sol_embed,
    minimax_h3_sol_embed_globals,
    minimax_h3_sol_attn_proj,
    minimax_h3_sol_attn_proj_int8,
    minimax_h3_sol_attn_proj_mxfp8,
    minimax_h3_sol_window_attn,
    minimax_h3_sol_global_attn,
    minimax_h3_sol_post_attn,
    minimax_h3_sol_post_attn_int8,
    minimax_h3_sol_post_attn_mxfp8,
    minimax_h3_sol_block_ffn,
    minimax_h3_sol_block_ffn_int8,
    minimax_h3_sol_block_ffn_mxfp8,
    minimax_h3_sol_final,
)

_STREAM = torch.float16


@pytest.fixture(autouse=True)
def _run_sol_builders_in_pyrun(monkeypatch):
    for builder in _SOL_BUILDERS:
        monkeypatch.setattr(builder, "run_mode", ax.RunMode.PYRUN)


@pytest.fixture
def init_ax():
    def _init(cores=1):
        ax.init(chip_num=1, core_num=cores)

    return _init


def _check(name, got, want, rtol, atol):
    got_f = got.float() if isinstance(got, torch.Tensor) else torch.tensor(got)
    want_f = want.float() if isinstance(want, torch.Tensor) else torch.tensor(want)
    assert got_f.shape == want_f.shape, f"{name}: shape {tuple(got_f.shape)} vs {tuple(want_f.shape)}"
    err = (got_f - want_f).abs().max().item()
    scale = want_f.abs().max().item() + 1e-9
    assert (
        err <= atol + rtol * scale
    ), f"{name}: max_abs_err={err:.5f} exceeds atol {atol} + rtol {rtol} * scale {scale:.3f}"


def _randn(rng, shape, scale=1.0, dtype=_STREAM):
    return (torch.from_numpy(rng.normal(0.0, scale, shape).astype(np.float32))).to(dtype)


def make_head_weights(rng):
    return {
        "post_quant_weight": _randn(rng, (LATENT_CHANNELS, LATENT_CHANNELS), 0.1),
        "post_quant_bias": _randn(rng, (LATENT_CHANNELS,), 0.1),
        "embed_weight": _randn(rng, (HIDDEN, LATENT_CHANNELS), 0.1),
        "embed_bias": _randn(rng, (HIDDEN,), 0.1),
        "register_tokens": _randn(rng, (REGISTER_TOKENS, HIDDEN), 0.1),
        "norm_weight": _randn(rng, (HIDDEN,), 0.05, torch.float32) + 1.0,
        "norm_bias": _randn(rng, (HIDDEN,), 0.05, torch.float32),
        "proj_weight": _randn(rng, (PATCH_DIM, HIDDEN), 0.02),
        "proj_bias": _randn(rng, (PATCH_DIM,), 0.02),
    }


def make_block_weights(rng):
    return {
        "norm1_weight": _randn(rng, (HIDDEN,), 0.05, torch.float32) + 1.0,
        "qkv_weight": _randn(rng, (HEADS * 3 * HEAD_DIM, HIDDEN), 0.02),
        "qkv_bias": _randn(rng, (HEADS * 3 * HEAD_DIM,), 0.02),
        "out_weight": _randn(rng, (HIDDEN, HIDDEN), 0.02),
        "out_bias": _randn(rng, (HIDDEN,), 0.02),
        "scale1": _randn(rng, (HIDDEN,), 0.5, torch.float32),
        "norm2_weight": _randn(rng, (HIDDEN,), 0.05, torch.float32) + 1.0,
        "w1_weight": _randn(rng, (2 * 8192, HIDDEN), 0.02),
        "w1_bias": _randn(rng, (2 * 8192,), 0.02),
        "w2_weight": _randn(rng, (HIDDEN, 8192), 0.02),
        "w2_bias": _randn(rng, (HIDDEN,), 0.02),
        "scale2": _randn(rng, (HIDDEN,), 0.5, torch.float32),
    }


def quantize_block(weights):
    """ConvRot-quantize the four GEMMs of one block; returns the int8 ABI."""
    quantized = {}
    for name in ("qkv", "out", "w1", "w2"):
        codes, scale = reference.quantize_convrot_weight(weights[f"{name}_weight"].float())
        quantized[name] = {
            "q": codes,
            "scale": scale.reshape(-1, 1).repeat(1, weights[f"{name}_weight"].shape[1] // 128).contiguous(),
            "scale1d": scale.reshape(-1),
            "bias": weights[f"{name}_bias"].float(),
        }
    return quantized


def quantize_block_mxfp8(weights):
    """MXFP8-quantize the four GEMMs of one block; returns the mxfp8 ABI."""
    quantized = {}
    for name in ("qkv", "out", "w1", "w2"):
        codes, scale, dequant = reference.quantize_mxfp8_weight(weights[f"{name}_weight"])
        quantized[name] = {
            "weight": codes,
            "scale": scale,
            "bias": weights[f"{name}_bias"],
            "dequant": dequant,
        }
    return quantized


def _oracle_embed(z, head_weights):
    """FP32 embed of block-major rows (tokens then globals)."""
    geo = SolGeometry.build(z.shape[2], z.shape[3], z.shape[4])
    voxels = z[0].permute(1, 2, 3, 0).reshape(-1, LATENT_CHANNELS).float()
    tokens = voxels[geo.token_src]
    projected = tokens @ head_weights["post_quant_weight"].float().T + head_weights["post_quant_bias"].float()
    embedded = projected @ head_weights["embed_weight"].float().T + head_weights["embed_bias"].float()
    x = torch.zeros(geo.pad_rows, HIDDEN, dtype=_STREAM)
    x[geo.token_rows] = embedded.to(_STREAM)
    for b in range(geo.nb):
        g0 = geo.starts[b + 1] - SOL_GLOBAL
        x[g0 : g0 + REGISTER_TOKENS] = head_weights["register_tokens"]
        # the 5th global row stays zero
    return x, geo


@pytest.mark.parametrize("latent_size, cores", [((3, 4, 4), 1), ((3, 4, 4), CORE_COUNT), ((2, 6, 5), 1)])
def test_sol_embed_matches_reference(init_ax, latent_size, cores):
    rng = np.random.default_rng(1000 + sum(latent_size))
    z = _randn(rng, (1, LATENT_CHANNELS, *latent_size), 1.0, torch.float32)
    head_weights = make_head_weights(rng)
    want, geo = _oracle_embed(z, head_weights)

    init_ax(cores)
    tokens = torch.zeros(1, geo.pad_rows, LATENT_CHANNELS, dtype=_STREAM)
    tokens[0, geo.token_rows] = z[0].permute(1, 2, 3, 0).reshape(-1, LATENT_CHANNELS)[geo.token_src].to(_STREAM)
    hidden = torch.zeros(1, geo.pad_rows, HIDDEN, dtype=_STREAM)
    band = hidden.shape[1]
    minimax_h3_sol_embed[cores](
        tokens[:, :band, :],
        head_weights["post_quant_weight"],
        head_weights["post_quant_bias"],
        head_weights["embed_weight"],
        head_weights["embed_bias"],
        hidden,
    )
    for b in range(geo.nb):
        g0 = geo.starts[b + 1] - SOL_GLOBAL
        minimax_h3_sol_embed_globals[cores](head_weights["register_tokens"], hidden[:, g0 : g0 + SOL_GLOBAL, :])
    real_rows = sum(geo.real_rows)
    _check(f"sol embed {latent_size} cores={cores}", hidden[0, :real_rows], want[:real_rows], rtol=3e-2, atol=3e-2)


def _proj_oracle_check(init_ax, cores, mode):
    latent_size = (3, 4, 4)
    rng = np.random.default_rng(2000)
    block_weights = make_block_weights(rng)
    quantized = quantize_block(block_weights) if mode == "int8" else None
    mxfp8 = quantize_block_mxfp8(block_weights) if mode == "mxfp8" else None
    geo = SolGeometry.build(*latent_size)
    rows = geo.real_rows[0]

    hidden = _randn(rng, (1, geo.pad_rows, HIDDEN), 1.0)
    # rows beyond the real ones would stay zero/nan-free garbage; zero them so
    # the oracle comparison on real rows is unaffected by padding flow.
    hidden[0, rows:] = 0

    init_ax(cores)
    q_slot = torch.zeros(geo.pad_rows, HEADS, HEAD_DIM, dtype=_STREAM)
    k_slot = torch.zeros_like(q_slot)
    v_slot = torch.zeros_like(q_slot)
    shift = geo.shifts[0]
    if mode == "int8":
        minimax_h3_sol_attn_proj_int8[cores](
            hidden,
            q_slot,
            k_slot,
            v_slot,
            shift.cos,
            shift.sin,
            block_weights["norm1_weight"],
            quantized["qkv"]["q"],
            quantized["qkv"]["scale"],
            quantized["qkv"]["bias"],
        )
    elif mode == "mxfp8":
        minimax_h3_sol_attn_proj_mxfp8[cores](
            hidden,
            q_slot,
            k_slot,
            v_slot,
            shift.cos,
            shift.sin,
            block_weights["norm1_weight"],
            mxfp8["qkv"]["weight"],
            mxfp8["qkv"]["scale"],
            mxfp8["qkv"]["bias"],
        )
    else:
        minimax_h3_sol_attn_proj[cores](
            hidden,
            q_slot,
            k_slot,
            v_slot,
            shift.cos,
            shift.sin,
            block_weights["norm1_weight"],
            block_weights["qkv_weight"],
            block_weights["qkv_bias"],
        )

    # oracle: norm1 -> qkv -> per-head rmsnorm + rope on the real rows
    normed = reference._rmsnorm_affine(hidden[0, :rows], block_weights["norm1_weight"])
    if mode == "int8":
        qkv = reference.int8_linear_ref(
            normed, quantized["qkv"]["q"], quantized["qkv"]["scale1d"], quantized["qkv"]["bias"]
        )
    elif mode == "mxfp8":
        qkv = (normed.float() @ mxfp8["qkv"]["dequant"].T + mxfp8["qkv"]["bias"].float()).to(_STREAM)
    else:
        qkv = (normed.float() @ block_weights["qkv_weight"].float().T + block_weights["qkv_bias"].float()).to(_STREAM)
    cos = shift.cos[:rows].float()
    sin = shift.sin[:rows].float()
    want = torch.zeros(3, geo.pad_rows, HEADS, HEAD_DIM)
    for h in range(HEADS):
        base = h * 3 * HEAD_DIM
        want[0, :rows, h] = reference._apply_rope(
            reference._rmsnorm_nonaffine(qkv[:, base : base + HEAD_DIM]), cos, sin
        ).float()
        want[1, :rows, h] = reference._apply_rope(
            reference._rmsnorm_nonaffine(qkv[:, base + HEAD_DIM : base + 2 * HEAD_DIM]), cos, sin
        ).float()
        want[2, :rows, h] = qkv[:, base + 2 * HEAD_DIM : base + 3 * HEAD_DIM].float()
    for got, w, name in ((q_slot, want[0], "q"), (k_slot, want[1], "k"), (v_slot, want[2], "v")):
        _check(f"sol attn_proj_{mode} {name}", got[:rows], w[:rows], rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("cores", [1, CORE_COUNT])
def test_sol_attn_proj_matches_reference(init_ax, cores):
    _proj_oracle_check(init_ax, cores, mode="fp16")


@pytest.mark.parametrize("cores", [1, CORE_COUNT])
def test_sol_attn_proj_int8_matches_reference(init_ax, cores):
    _proj_oracle_check(init_ax, cores, mode="int8")


@pytest.mark.parametrize("cores", [1, CORE_COUNT])
def test_sol_attn_proj_mxfp8_matches_reference(init_ax, cores):
    _proj_oracle_check(init_ax, cores, mode="mxfp8")


@pytest.mark.parametrize("latent_size", [(3, 4, 4), (11, 20, 20)])
def test_sol_window_and_global_attn_match_reference(init_ax, latent_size):
    """All window batches + global attention of one shift vs the oracle."""
    rng = np.random.default_rng(3000 + sum(latent_size))
    geo = SolGeometry.build(*latent_size)
    init_ax(CORE_COUNT)
    ring = geo.ring_rows

    for shift_index in (0, 1):
        shift = geo.shifts[shift_index]
        q_all = _randn(rng, (ring, HEADS, HEAD_DIM), 1.0)
        k_all = _randn(rng, (ring, HEADS, HEAD_DIM), 1.0)
        v_all = _randn(rng, (ring, HEADS, HEAD_DIM), 1.0)
        q_o = q_all.float()
        k_o = k_all.float()
        v_o = v_all.float()
        want = torch.zeros(geo.pad_rows, HIDDEN)

        for b in range(geo.nb):
            r0, r1 = geo.starts[b], geo.starts[b + 1]
            for batch in shift.windows_at[b]:
                scratch = torch.zeros(batch.n_w, batch.width, HIDDEN, dtype=_STREAM)
                minimax_h3_sol_window_attn[CORE_COUNT](q_all, k_all, v_all, batch.q_idx, batch.kv_idx, scratch)
                for w in range(batch.n_w):
                    rows = batch.q_idx[w * batch.width : (w + 1) * batch.width].long()
                    kv = batch.kv_idx[w * batch.kv_width : (w + 1) * batch.kv_width].long()
                    want[rows] = reference._attend(q_o[rows], k_o[kv], v_o[kv])
                    _check(
                        f"window {latent_size} shift{shift_index} b{b} w{w}",
                        scratch[w].float(),
                        want[rows].to(_STREAM).float(),
                        rtol=5e-2,
                        atol=5e-2,
                    )
            # global rows attend the whole block slot
            g0 = geo.gslot[b]
            scratch = torch.zeros(1, SOL_GLOBAL, HIDDEN, dtype=_STREAM)
            minimax_h3_sol_global_attn[1](
                q_all,
                k_all[(b % SOL_RING) * geo.slot_pad : (b % SOL_RING) * geo.slot_pad + geo.real_rows[b]],
                v_all[(b % SOL_RING) * geo.slot_pad : (b % SOL_RING) * geo.slot_pad + geo.real_rows[b]],
                g0,
                scratch,
            )
            # the oracle works in ring space: block rows live at the slot origin
            slot = torch.arange((b % SOL_RING) * geo.slot_pad, (b % SOL_RING) * geo.slot_pad + geo.real_rows[b])
            want_g = reference._attend(q_o[g0.long()], k_o[slot], v_o[slot])
            _check(
                f"global {latent_size} shift{shift_index} b{b}",
                scratch[0].float(),
                want_g.to(_STREAM).float(),
                rtol=5e-2,
                atol=5e-2,
            )


def _post_attn_oracle_check(init_ax, mode):
    rng = np.random.default_rng(4000)
    block_weights = make_block_weights(rng)
    quantized = quantize_block(block_weights) if mode == "int8" else None
    mxfp8 = quantize_block_mxfp8(block_weights) if mode == "mxfp8" else None
    rows = 512
    scratch = _randn(rng, (rows * 4, HIDDEN), 1.0)
    hidden = _randn(rng, (1, rows, HIDDEN), 1.0)
    perm = torch.arange(rows, dtype=torch.int32)  # identity slice
    hidden_out = torch.zeros_like(hidden)

    init_ax(CORE_COUNT)
    if mode == "int8":
        minimax_h3_sol_post_attn_int8[CORE_COUNT](
            scratch[:rows],
            perm,
            hidden,
            hidden_out,
            quantized["out"]["q"],
            quantized["out"]["scale"],
            quantized["out"]["bias"],
            block_weights["scale1"],
        )
        projected = reference.int8_linear_ref(
            scratch[:rows], quantized["out"]["q"], quantized["out"]["scale1d"], quantized["out"]["bias"]
        ).float()
    elif mode == "mxfp8":
        minimax_h3_sol_post_attn_mxfp8[CORE_COUNT](
            scratch[:rows],
            perm,
            hidden,
            hidden_out,
            mxfp8["out"]["weight"],
            mxfp8["out"]["scale"],
            mxfp8["out"]["bias"],
            block_weights["scale1"],
        )
        projected = scratch[:rows].float() @ mxfp8["out"]["dequant"].T + mxfp8["out"]["bias"].float()
        projected = projected.to(_STREAM).float()
    else:
        minimax_h3_sol_post_attn[CORE_COUNT](
            scratch[:rows],
            perm,
            hidden,
            hidden_out,
            block_weights["out_weight"],
            block_weights["out_bias"],
            block_weights["scale1"],
        )
        projected = scratch[:rows].float() @ block_weights["out_weight"].float().T + block_weights["out_bias"].float()
        projected = projected.to(_STREAM).float()
    want = (hidden[0].float() + projected * block_weights["scale1"].float()).to(_STREAM)
    _check(f"sol post_attn_{mode}", hidden_out[0], want, rtol=5e-2, atol=5e-2)


def test_sol_post_attn_matches_reference(init_ax):
    _post_attn_oracle_check(init_ax, mode="fp16")


def test_sol_post_attn_int8_matches_reference(init_ax):
    _post_attn_oracle_check(init_ax, mode="int8")


def test_sol_post_attn_mxfp8_matches_reference(init_ax):
    _post_attn_oracle_check(init_ax, mode="mxfp8")


def _ffn_oracle_check(init_ax, mode):
    rng = np.random.default_rng(4500)
    block_weights = make_block_weights(rng)
    quantized = quantize_block(block_weights) if mode == "int8" else None
    mxfp8 = quantize_block_mxfp8(block_weights) if mode == "mxfp8" else None
    rows = 512
    hidden = _randn(rng, (1, rows, HIDDEN), 1.0)
    hidden_out = torch.zeros_like(hidden)

    init_ax(CORE_COUNT)
    if mode == "int8":
        minimax_h3_sol_block_ffn_int8[CORE_COUNT](
            hidden,
            hidden_out,
            block_weights["norm2_weight"],
            quantized["w1"]["q"],
            quantized["w1"]["scale"],
            quantized["w1"]["bias"],
            quantized["w2"]["q"],
            quantized["w2"]["scale"],
            quantized["w2"]["bias"],
            block_weights["scale2"],
        )
        h2 = hidden[0].float()
        normed = reference._rmsnorm_affine(hidden[0], block_weights["norm2_weight"])
        ff_out = reference.int8_ffn_ref(
            normed,
            quantized["w1"]["q"],
            quantized["w1"]["scale1d"],
            quantized["w1"]["bias"],
            quantized["w2"]["q"],
            quantized["w2"]["scale1d"],
            quantized["w2"]["bias"],
        ).float()
    else:
        if mode == "mxfp8":
            minimax_h3_sol_block_ffn_mxfp8[CORE_COUNT](
                hidden,
                hidden_out,
                block_weights["norm2_weight"],
                mxfp8["w1"]["weight"],
                mxfp8["w1"]["scale"],
                mxfp8["w1"]["bias"],
                mxfp8["w2"]["weight"],
                mxfp8["w2"]["scale"],
                mxfp8["w2"]["bias"],
                block_weights["scale2"],
            )
            w1, b1 = mxfp8["w1"]["dequant"], mxfp8["w1"]["bias"].float()
            w2, b2 = mxfp8["w2"]["dequant"], mxfp8["w2"]["bias"].float()
        else:
            minimax_h3_sol_block_ffn[CORE_COUNT](
                hidden,
                hidden_out,
                block_weights["norm2_weight"],
                block_weights["w1_weight"],
                block_weights["w1_bias"],
                block_weights["w2_weight"],
                block_weights["w2_bias"],
                block_weights["scale2"],
            )
            w1, b1 = block_weights["w1_weight"].float(), block_weights["w1_bias"].float()
            w2, b2 = block_weights["w2_weight"].float(), block_weights["w2_bias"].float()
        h2 = hidden[0].float()
        normed = reference._rmsnorm_affine(hidden[0], block_weights["norm2_weight"]).float()
        inner = w1.shape[0] // 2
        gate = normed @ w1[:inner].T + b1[:inner]
        up = normed @ w1[inner:].T + b1[inner:]
        activated = torch.nn.functional.silu(gate) * up
        ff_out = (activated @ w2.T + b2).to(_STREAM).float()
    want = (h2 + ff_out * block_weights["scale2"].float()).to(_STREAM)
    _check(f"sol block_ffn_{mode}", hidden_out[0], want, rtol=5e-2, atol=5e-2)


def test_sol_block_ffn_matches_reference(init_ax):
    _ffn_oracle_check(init_ax, mode="fp16")


def test_sol_block_ffn_int8_matches_reference(init_ax):
    _ffn_oracle_check(init_ax, mode="int8")


def test_sol_block_ffn_mxfp8_matches_reference(init_ax):
    _ffn_oracle_check(init_ax, mode="mxfp8")


def _state_dict_of(head_weights, blocks, quantized_blocks=None, mxfp8_blocks=None):
    state_dict = {
        "post_quant_conv.weight": head_weights["post_quant_weight"].reshape(LATENT_CHANNELS, LATENT_CHANNELS, 1, 1, 1),
        "post_quant_conv.bias": head_weights["post_quant_bias"],
        "decoder.x_embedder.weight": head_weights["embed_weight"],
        "decoder.x_embedder.bias": head_weights["embed_bias"],
        "decoder.register_tokens": head_weights["register_tokens"].unsqueeze(0),
        "decoder.norm_out.weight": head_weights["norm_weight"],
        "decoder.norm_out.bias": head_weights["norm_bias"],
        "decoder.proj_out.weight": head_weights["proj_weight"],
        "decoder.proj_out.bias": head_weights["proj_bias"],
    }
    checkpoint_names = {
        "norm1_weight": "norm1.weight",
        "qkv_weight": "attn.to_qkv.weight",
        "qkv_bias": "attn.to_qkv.bias",
        "out_weight": "attn.to_out.weight",
        "out_bias": "attn.to_out.bias",
        "scale1": "scale1",
        "norm2_weight": "norm2.weight",
        "w1_weight": "ff.w1.weight",
        "w1_bias": "ff.w1.bias",
        "w2_weight": "ff.w2.weight",
        "w2_bias": "ff.w2.bias",
        "scale2": "scale2",
    }
    marker = torch.tensor(
        list(b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'), dtype=torch.uint8
    )
    mxfp8_marker = torch.tensor(list(b'{"format": "mxfp8", "groupsize": 32}'), dtype=torch.uint8)
    for layer, weights in enumerate(blocks):
        for name, checkpoint_name in checkpoint_names.items():
            state_dict[f"decoder.blocks.{layer}.{checkpoint_name}"] = weights[name]
        if quantized_blocks is not None:
            q = quantized_blocks[layer]
            for name, gemm in (("attn.to_qkv", "qkv"), ("attn.to_out", "out"), ("ff.w1", "w1"), ("ff.w2", "w2")):
                state_dict[f"decoder.blocks.{layer}.{name}.weight"] = q[gemm]["q"]
                state_dict[f"decoder.blocks.{layer}.{name}.weight_scale"] = q[gemm]["scale1d"].reshape(-1, 1)
                state_dict[f"decoder.blocks.{layer}.{name}.comfy_quant"] = marker
        if mxfp8_blocks is not None:
            q = mxfp8_blocks[layer]
            for name, gemm in (("attn.to_qkv", "qkv"), ("attn.to_out", "out"), ("ff.w1", "w1"), ("ff.w2", "w2")):
                state_dict[f"decoder.blocks.{layer}.{name}.weight"] = q[gemm]["weight"]
                state_dict[f"decoder.blocks.{layer}.{name}.weight_scale"] = q[gemm]["scale"]
                state_dict[f"decoder.blocks.{layer}.{name}.comfy_quant"] = mxfp8_marker
    return state_dict


@pytest.mark.parametrize("latent_size", [(3, 4, 4), (11, 20, 20)])
def test_sol_runner_end_to_end(init_ax, latent_size):
    rng = np.random.default_rng(5000 + sum(latent_size))
    z = _randn(rng, (1, LATENT_CHANNELS, *latent_size), 1.0, torch.float32)
    head_weights = make_head_weights(rng)
    blocks = [make_block_weights(rng), make_block_weights(rng)]

    init_ax(CORE_COUNT)
    runner = MiniMaxH3SolVAERunner(_state_dict_of(head_weights, blocks))
    pixels = runner.decode(z)

    want = reference.reference_sol_decode(z, head_weights, blocks)
    _check(f"sol runner decode {latent_size}", pixels[0], want[0], rtol=8e-2, atol=8e-2)


def test_sol_runner_end_to_end_int8(init_ax):
    latent_size = (3, 4, 4)
    rng = np.random.default_rng(5500)
    z = _randn(rng, (1, LATENT_CHANNELS, *latent_size), 1.0, torch.float32)
    head_weights = make_head_weights(rng)
    blocks = [make_block_weights(rng)]
    quantized = [quantize_block(blocks[0])]

    init_ax(CORE_COUNT)
    runner = MiniMaxH3SolVAERunner(_state_dict_of(head_weights, blocks, quantized), weight_dtype="int8")
    pixels = runner.decode(z)

    want = reference.reference_sol_decode(z, head_weights, blocks, quantized_blocks=quantized)
    _check("sol runner decode int8", pixels[0], want[0], rtol=8e-2, atol=8e-2)


def test_sol_runner_end_to_end_mxfp8(init_ax):
    latent_size = (3, 4, 4)
    rng = np.random.default_rng(5600)
    z = _randn(rng, (1, LATENT_CHANNELS, *latent_size), 1.0, torch.float32)
    head_weights = make_head_weights(rng)
    blocks = [make_block_weights(rng)]
    mxfp8 = [quantize_block_mxfp8(blocks[0])]

    init_ax(CORE_COUNT)
    runner = MiniMaxH3SolVAERunner(_state_dict_of(head_weights, blocks, mxfp8_blocks=mxfp8), weight_dtype="mxfp8")
    pixels = runner.decode(z)

    # oracle: the fp16 reference on the dequantized MXFP8 weight view
    dequant_blocks = []
    for q, b in zip(mxfp8, blocks):
        d = dict(b)
        for gemm in ("qkv", "out", "w1", "w2"):
            d[f"{gemm}_weight"] = q[gemm]["dequant"]
        dequant_blocks.append(d)
    want = reference.reference_sol_decode(z, head_weights, dequant_blocks)
    _check("sol runner decode mxfp8", pixels[0], want[0], rtol=8e-2, atol=8e-2)


def test_sol_kernels_crun(init_ax):
    """One small end-to-end decode compiled through the multi-core CRUN path."""
    for builder in _SOL_BUILDERS:
        builder.run_mode = ax.RunMode.CRUN
    try:
        latent_size = (3, 4, 4)
        rng = np.random.default_rng(6000)
        z = _randn(rng, (1, LATENT_CHANNELS, *latent_size), 1.0, torch.float32)
        head_weights = make_head_weights(rng)
        blocks = [make_block_weights(rng)]

        init_ax(CORE_COUNT)
        runner = MiniMaxH3SolVAERunner(_state_dict_of(head_weights, blocks))
        pixels = runner.decode(z)

        want = reference.reference_sol_decode(z, head_weights, blocks)
        _check("sol crun decode", pixels[0], want[0], rtol=8e-2, atol=8e-2)
    finally:
        for builder in _SOL_BUILDERS:
            builder.run_mode = ax.RunMode.PYRUN
