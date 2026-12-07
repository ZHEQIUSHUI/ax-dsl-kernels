"""GGUF to AX8860 runtime-bank conversion for Qwen3.8-Flash-Next.

The GGUF converter stores routed experts in GGML NVFP4's 36-byte block layout
and keeps dense text weights in BF16.  AX MatMul consumes the nibbles and the
E4M3 block scales as separate tensors, so this loader splits the two without
requantizing.  Every bank keeps layer as its leading runtime axis; callers use
``bank_access.load_tile`` to select a layer inside a fused graph.
"""

from __future__ import annotations

from collections.abc import Iterable

import gguf
import numpy as np
import torch

from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


def _reader(path: str) -> tuple[gguf.GGUFReader, dict[str, gguf.ReaderTensor]]:
    reader = gguf.GGUFReader(path)
    return reader, {tensor.name: tensor for tensor in reader.tensors}


def _tensor(tensors, name: str) -> gguf.ReaderTensor:
    try:
        return tensors[name]
    except KeyError as error:
        raise KeyError(f"missing GGUF tensor {name!r}") from error


def _bf16(tensors, name: str) -> torch.Tensor:
    data = np.asarray(_tensor(tensors, name).data)
    assert data.dtype == np.uint8 and data.shape[-1] % 2 == 0, (name, data.shape, data.dtype)
    words = np.ascontiguousarray(data).view("<u2")
    return torch.from_numpy(words.copy()).view(torch.bfloat16)


def _bf16_from_f32(tensors, name: str) -> torch.Tensor:
    """Convert a checkpoint-ready FP32 tensor to the kernel's BF16 activation type."""
    return _f32(tensors, name).to(torch.bfloat16)


def _f32(tensors, name: str) -> torch.Tensor:
    data = np.asarray(_tensor(tensors, name).data)
    assert data.dtype == np.float32, (name, data.dtype)
    return torch.from_numpy(np.ascontiguousarray(data).copy())


def _meta_shape(tensors, name: str) -> tuple[int, ...]:
    """Logical GGUF shape (the reader exposes the axes reversed)."""
    return tuple(reversed(tuple(int(d) for d in _tensor(tensors, name).shape)))


def _scale_name(name: str) -> str:
    assert name.endswith(".weight"), name
    return name[:-len(".weight")] + ".scale"


def _nvfp4_dense(data: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """GGML 2-D ``[OC, K/64*36]`` -> packed nibbles and E4M3 block scales."""
    output_channels, packed_width = data.shape
    assert packed_width % 36 == 0, data.shape
    k = packed_width // 36 * 64
    blocks = data.reshape(output_channels, k // 64, 36)
    scales = np.ascontiguousarray(blocks[:, :, :4]).reshape(
        output_channels, k // 16
    )
    nibbles = blocks[:, :, 4:].reshape(output_channels, k // 16, 8)
    codes = np.empty((output_channels, k // 16, 16), dtype=np.uint8)
    codes[:, :, :8] = nibbles & 0xF
    codes[:, :, 8:] = nibbles >> 4
    packed = np.ascontiguousarray(
        codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
    ).reshape(output_channels, k // 2)
    return (
        torch.from_numpy(packed).view(torch.float4_e2m1fn_x2),
        torch.from_numpy(scales).view(torch.float8_e4m3fn),
    )


def _mxfp8_dense(data: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """GGML ``[OC, K/32*33]`` -> E4M3 bytes and E8M0 block scales."""
    data = np.asarray(data)
    assert data.dtype == np.uint8, data.dtype
    if data.ndim == 2:
        output_channels, packed_width = data.shape
        assert packed_width % 33 == 0, data.shape
        blocks = data.reshape(output_channels, packed_width // 33, 33)
    elif data.ndim == 3:
        output_channels, groups, width = data.shape
        assert width == 33, data.shape
        blocks = data
    else:
        raise ValueError(f"unexpected MXFP8 tensor shape {data.shape}")
    scales = np.ascontiguousarray(blocks[:, :, 0])
    codes = np.ascontiguousarray(blocks[:, :, 1:]).reshape(output_channels, -1)
    return (
        torch.from_numpy(codes).view(torch.float8_e4m3fn),
        torch.from_numpy(scales).view(torch.float8_e8m0fnu),
    )


def _dense_weight(tensors, name: str, *, meta: bool):
    """Return ``(weight, block_scale, scale2)``; scales are None for BF16."""
    tensor = _tensor(tensors, name)
    tensor_type = tensor.tensor_type.name
    if tensor_type not in ("NVFP4", "MXFP8"):
        return (_bf16_empty(meta, tensors, name) if meta else _bf16(tensors, name),
                None, None)
    shape = _meta_shape(tensors, name)
    assert len(shape) == 2, (name, shape)
    output_channels, k = shape
    if tensor_type == "MXFP8":
        if k % 32:
            raise ValueError(f"{name}: MXFP8 K={k} is not a multiple of 32")
        if meta:
            weight = torch.empty(
                (output_channels, k), dtype=torch.float8_e4m3fn
            )
            scale = torch.empty(
                (output_channels, k // 32), dtype=torch.float8_e8m0fnu
            )
            return weight, scale, None
        weight, scale = _mxfp8_dense(np.asarray(tensor.data))
        return weight, scale, None
    if meta:
        weight = torch.empty(
            (output_channels, k // 2), dtype=torch.float4_e2m1fn_x2
        )
        scale = torch.empty(
            (output_channels, k // 16), dtype=torch.float8_e4m3fn
        )
        scale2 = torch.empty((1,), dtype=torch.float32)
        return weight, scale, scale2
    weight, scale = _nvfp4_dense(np.asarray(tensor.data))
    scale2 = _f32(tensors, _scale_name(name))
    return weight, scale, scale2


def _bf16_empty(meta: bool, tensors, name: str) -> torch.Tensor:
    assert meta
    return torch.empty(_meta_shape(tensors, name), dtype=torch.bfloat16)


def _zero_centered(tensors, name: str) -> torch.Tensor:
    """Undo the converter's ``1 + checkpoint`` fold for model RMSNorm gains."""
    return (_f32(tensors, name) - 1.0).contiguous()


def _stack(values: list[torch.Tensor], name: str) -> torch.Tensor:
    assert values, f"empty bank {name}"
    return torch.stack(values).contiguous()


def _stack_scale2(values: list[torch.Tensor | None], name: str):
    if values[0] is None:
        assert all(value is None for value in values), name
        return None
    assert all(value is not None for value in values), name
    return _stack(values, name)


def _expert_nvfp4(data: np.ndarray, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GGML ``[E, OC, K/64*36]`` -> packed nibbles and E4M3 block scales."""
    experts, output_channels, packed_width = data.shape
    assert packed_width == k // 64 * 36, (data.shape, k)
    packed = np.empty((experts, output_channels, k // 2), dtype=np.uint8)
    scales = np.empty((experts, output_channels, k // 16), dtype=np.uint8)
    for expert in range(experts):
        blocks = data[expert].reshape(output_channels, k // 64, 36)
        scales[expert] = blocks[:, :, :4].reshape(output_channels, k // 16)
        nibbles = blocks[:, :, 4:].reshape(output_channels, k // 16, 8)
        codes = np.empty((output_channels, k // 16, 16), dtype=np.uint8)
        codes[:, :, :8] = nibbles & 0xF
        codes[:, :, 8:] = nibbles >> 4
        # AX packs consecutive checkpoint elements in one byte (low nibble first).
        packed[expert] = (
            codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
        ).reshape(output_channels, k // 2)
    packed_t = torch.from_numpy(packed).view(torch.float4_e2m1fn_x2)
    scale_t = torch.from_numpy(scales).view(torch.float8_e4m3fn)
    return packed_t, scale_t


def _grouped_v_heads(tensor: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
    """Undo the GGUF converter's V-head tiling for the NPU GDN contract.

    llama.cpp reorders the 48 value heads from grouped-by-key-head to tiled
    ``[k0,k1,...,k15] x 3`` so ggml can broadcast.  The AX GDN kernel expands
    each core's four key heads consecutively (grouped), so restore the
    checkpoint order before handing the bank to the kernel.
    """
    keys = ACTIVE.linear_num_key_heads
    per_key = ACTIVE.value_heads_per_key
    shape = list(tensor.shape)
    dim %= len(shape)
    tiled = tensor.reshape(shape[:dim] + [per_key, keys, head_dim] + shape[dim + 1 :])
    perm = list(range(tiled.ndim))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tiled.permute(*perm).contiguous().reshape(shape)


def _split_core_rows(weight: torch.Tensor, core: int = 4) -> torch.Tensor:
    assert weight.shape[0] % core == 0
    return weight


def load_runtime_weights(
    path: str,
    *,
    layers: Iterable[int] | None = None,
    with_moe: bool = True,
    with_experts: bool = True,
    with_head: bool = True,
    meta: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Load selected text layers into contiguous runtime banks.

    ``layers`` preserves order. GDN and QSA banks contain only their own layer
    types; the model derives their bank indices from the fixed 3:1 block
    layout. Pass ``with_experts=False`` for dense-layer debugging.
    """
    _, tensors = _reader(path)
    if meta:
        def _shape(name):
            # GGUF metadata stores the logical tensor shape; ReaderTensor.data
            # exposes the same tensor with its axes reversed.
            return tuple(reversed(tuple(int(d) for d in _tensor(tensors, name).shape)))
        def _bf16(t, name):
            return torch.empty(_shape(name), dtype=torch.bfloat16)
        def _bf16_from_f32(t, name):
            return torch.empty(_shape(name), dtype=torch.bfloat16)
        def _f32(t, name):
            return torch.empty(_shape(name), dtype=torch.float32)
        def _zero_centered(t, name):
            return torch.empty(_shape(name), dtype=torch.float32)
    else:
        _bf16 = globals()["_bf16"]
        _bf16_from_f32 = globals()["_bf16_from_f32"]
        _f32 = globals()["_f32"]
        _zero_centered = globals()["_zero_centered"]
    layer_ids = list(range(ACTIVE.num_layers)) if layers is None else list(layers)
    assert layer_ids and all(0 <= layer < ACTIVE.num_layers for layer in layer_ids)
    gdn_ids = [layer for layer in layer_ids if layer % 4 != 3]
    qsa_ids = [layer for layer in layer_ids if layer % 4 == 3]
    has_all_blocks = layer_ids == list(range(ACTIVE.num_layers))
    out: dict[str, torch.Tensor | None] = {}

    for prefix in ("hc_attn", "hc_ffn"):
        out[f"{prefix}_norm"] = _stack(
            [_zero_centered(tensors, f"blk.{l}.{prefix}_norm.weight") for l in layer_ids],
            f"{prefix}_norm",
        )
        out[f"{prefix}_inject"] = _stack(
            [_bf16(tensors, f"blk.{l}.{prefix}_inject.weight") for l in layer_ids],
            f"{prefix}_inject",
        )
        for direction in ("down", "up"):
            loaded = [
                _dense_weight(
                    tensors, f"blk.{l}.{prefix}_{direction}.weight", meta=meta
                )
                for l in layer_ids
            ]
            out[f"{prefix}_{direction}"] = _stack(
                [item[0] for item in loaded], f"{prefix}_{direction}"
            )
            if loaded[0][1] is None:
                out[f"{prefix}_{direction}_scale"] = None
                out[f"{prefix}_{direction}_scale2"] = None
            else:
                out[f"{prefix}_{direction}_scale"] = _stack(
                    [item[1] for item in loaded], f"{prefix}_{direction}_scale"
                )
                out[f"{prefix}_{direction}_scale2"] = _stack_scale2(
                    [item[2] for item in loaded], f"{prefix}_{direction}_scale2"
                )

    if gdn_ids:
        qkv = [
            _dense_weight(tensors, f"blk.{l}.attn_qkv.weight", meta=meta)
            for l in gdn_ids
        ]
        gate = [
            _dense_weight(tensors, f"blk.{l}.attn_gate.weight", meta=meta)
            for l in gdn_ids
        ]
        ssm_out = [
            _dense_weight(tensors, f"blk.{l}.ssm_out.weight", meta=meta)
            for l in gdn_ids
        ]
        qk = ACTIVE.gdn_q_width
        vdim = ACTIVE.linear_value_head_dim
        out["gdn_w_q"] = _stack([w[0][:qk] for w in qkv], "gdn_w_q")
        out["gdn_w_k"] = _stack([w[0][qk:2 * qk] for w in qkv], "gdn_w_k")
        out["gdn_w_v"] = _stack(
            [_grouped_v_heads(w[0][2 * qk:], 0, vdim) for w in qkv], "gdn_w_v"
        )
        out["gdn_w_z"] = _stack(
            [_grouped_v_heads(w[0], 0, vdim) for w in gate],
            "gdn_w_z",
        )
        out["gdn_w_a"] = _stack(
            [
                _grouped_v_heads(_bf16(tensors, f"blk.{l}.ssm_alpha.weight"), 0, 1)
                for l in gdn_ids
            ],
            "gdn_w_a",
        )
        out["gdn_w_b"] = _stack(
            [
                _grouped_v_heads(_bf16(tensors, f"blk.{l}.ssm_beta.weight"), 0, 1)
                for l in gdn_ids
            ],
            "gdn_w_b",
        )
        # Packed NVFP4 banks hold two nibbles per byte, so one V head spans
        # ``vdim // 2`` physical columns; BF16 and MXFP8 keep the full width.
        o_head_dim = (
            vdim // 2 if ssm_out[0][0].dtype == torch.float4_e2m1fn_x2 else vdim
        )
        out["gdn_w_o"] = _stack(
            [_grouped_v_heads(w[0], 1, o_head_dim) for w in ssm_out],
            "gdn_w_o",
        )
        for key, loaded, axis, rows, head_dim, grouped in (
            ("gdn_w_q", qkv, 0, slice(0, qk), vdim, False),
            ("gdn_w_k", qkv, 0, slice(qk, 2 * qk), vdim, False),
            ("gdn_w_v", qkv, 0, slice(2 * qk, None), vdim, True),
            ("gdn_w_z", gate, 0, slice(None), vdim, True),
            ("gdn_w_o", ssm_out, 1, slice(None), vdim, True),
        ):
            if loaded[0][1] is None:
                out[key + "_scale"] = None
                out[key + "_scale2"] = None
                continue
            out[key + "_scale"] = _stack(
                [
                    (
                        _grouped_v_heads(
                            item[1][rows], axis,
                            (
                                head_dim // (
                                    32 if item[1].dtype == torch.float8_e8m0fnu else 16
                                )
                                if axis == 1 else head_dim
                            ),
                        )
                        if grouped else item[1][rows]
                    )
                    for item in loaded
                ],
                key + "_scale",
            )
            out[key + "_scale2"] = _stack_scale2(
                [item[2] for item in loaded], key + "_scale2"
            )
        out["gdn_a_log"] = _stack(
            [
                _grouped_v_heads(torch.log(-_f32(tensors, f"blk.{l}.ssm_a")), 0, 1)
                for l in gdn_ids
            ],
            "gdn_a_log",
        )
        out["gdn_dt_bias"] = _stack(
            [
                _grouped_v_heads(_f32(tensors, f"blk.{l}.ssm_dt.bias"), 0, 1)
                for l in gdn_ids
            ],
            "gdn_dt_bias",
        )
        out["gdn_o_norm"] = _stack(
            [_f32(tensors, f"blk.{l}.ssm_norm.weight") for l in gdn_ids],
            "gdn_o_norm",
        )
        conv = [
            _f32(tensors, f"blk.{l}.ssm_conv1d.weight").to(torch.bfloat16)
            for l in gdn_ids
        ]
        out["gdn_w_q_conv"] = _stack(
            [w[:qk].reshape(qk, 1, 4) for w in conv], "gdn_w_q_conv"
        )
        out["gdn_w_k_conv"] = _stack(
            [w[qk:2 * qk].reshape(qk, 1, 4) for w in conv], "gdn_w_k_conv"
        )
        out["gdn_w_v_conv"] = _stack(
            [_grouped_v_heads(w[2 * qk:].reshape(ACTIVE.gdn_v_width, 1, 4),
                              0, vdim) for w in conv],
            "gdn_w_v_conv",
        )
    else:
        for name in (
            "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a",
            "gdn_w_b", "gdn_w_o", "gdn_a_log", "gdn_dt_bias",
            "gdn_o_norm", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
            "gdn_w_q_scale", "gdn_w_q_scale2", "gdn_w_k_scale",
            "gdn_w_k_scale2", "gdn_w_v_scale", "gdn_w_v_scale2",
            "gdn_w_z_scale", "gdn_w_z_scale2", "gdn_w_o_scale",
            "gdn_w_o_scale2",
        ):
            out[name] = None

    if qsa_ids:
        for bank, source in (
            ("qsa_w_q", "attn_q"),
            ("qsa_w_k", "attn_k"),
            ("qsa_w_v", "attn_v"),
            ("qsa_w_o", "attn_output"),
        ):
            loaded = [
                _dense_weight(tensors, f"blk.{l}.{source}.weight", meta=meta)
                for l in qsa_ids
            ]
            out[bank] = _stack([item[0] for item in loaded], bank)
            if loaded[0][1] is None:
                out[bank + "_scale"] = None
                out[bank + "_scale2"] = None
            else:
                out[bank + "_scale"] = _stack(
                    [item[1] for item in loaded], bank + "_scale"
                )
                out[bank + "_scale2"] = _stack_scale2(
                    [item[2] for item in loaded], bank + "_scale2"
                )
        out["qsa_q_norm"] = _stack(
            [_zero_centered(tensors, f"blk.{l}.attn_q_norm.weight") for l in qsa_ids],
            "qsa_q_norm",
        )
        out["qsa_k_norm"] = _stack(
            [_zero_centered(tensors, f"blk.{l}.attn_k_norm.weight") for l in qsa_ids],
            "qsa_k_norm",
        )
        index_q = [
            _dense_weight(tensors, f"blk.{l}.indexer.q_proj.weight", meta=meta)
            for l in qsa_ids
        ]
        index_k = [
            _dense_weight(tensors, f"blk.{l}.indexer.k_proj.weight", meta=meta)
            for l in qsa_ids
        ]
        out["qsa_w_index_qk"] = _stack(
            [torch.cat((q[0], k[0]), dim=0) for q, k in zip(index_q, index_k)],
            "qsa_w_index_qk",
        )
        if index_q[0][1] is None:
            out["qsa_w_index_qk_scale"] = None
            out["qsa_w_index_q_scale2"] = None
            out["qsa_w_index_k_scale2"] = None
        else:
            out["qsa_w_index_qk_scale"] = _stack(
                [torch.cat((q[1], k[1]), dim=0) for q, k in zip(index_q, index_k)],
                "qsa_w_index_qk_scale",
            )
            out["qsa_w_index_q_scale2"] = _stack_scale2(
                [q[2] for q in index_q], "qsa_w_index_q_scale2"
            )
            out["qsa_w_index_k_scale2"] = _stack_scale2(
                [k[2] for k in index_k], "qsa_w_index_k_scale2"
            )
        out["qsa_index_q_norm"] = _stack(
            [_zero_centered(tensors, f"blk.{l}.indexer.q_norm.weight") for l in qsa_ids],
            "qsa_index_q_norm",
        )
        out["qsa_index_k_norm"] = _stack(
            [_zero_centered(tensors, f"blk.{l}.indexer.k_norm.weight") for l in qsa_ids],
            "qsa_index_k_norm",
        )
    else:
        for name in (
            "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm",
            "qsa_k_norm", "qsa_w_index_qk", "qsa_index_q_norm",
            "qsa_index_k_norm",
            "qsa_w_q_scale", "qsa_w_q_scale2", "qsa_w_k_scale",
            "qsa_w_k_scale2", "qsa_w_v_scale", "qsa_w_v_scale2",
            "qsa_w_o_scale", "qsa_w_o_scale2", "qsa_w_index_qk_scale",
            "qsa_w_index_q_scale2", "qsa_w_index_k_scale2",
        ):
            out[name] = None

    if with_moe:
        out["moe_route"] = _stack(
            [_bf16_from_f32(tensors, f"blk.{l}.ffn_gate_inp.weight") for l in layer_ids],
            "moe_route",
        )
        out["moe_route_scale"] = torch.ones(
            (len(layer_ids), ACTIVE.num_experts), dtype=torch.float32
        )
        out["moe_route_scale2"] = torch.ones(
            (len(layer_ids), 1), dtype=torch.float32
        )
        out["moe_shared_gate"] = _stack(
            [
                _bf16_from_f32(tensors, f"blk.{l}.ffn_gate_inp_shexp.weight").T.contiguous()
                for l in layer_ids
            ],
            "moe_shared_gate",
        )
        for bank, source in (
            ("moe_shared_gate_proj", "ffn_gate_shexp"),
            ("moe_shared_up_proj", "ffn_up_shexp"),
            ("moe_shared_down_proj", "ffn_down_shexp"),
        ):
            loaded = [
                _dense_weight(tensors, f"blk.{l}.{source}.weight", meta=meta)
                for l in layer_ids
            ]
            out[bank] = _stack([item[0] for item in loaded], bank)
            if loaded[0][1] is None:
                out[bank + "_scale"] = None
                out[bank + "_scale2"] = None
            else:
                out[bank + "_scale"] = _stack(
                    [item[1] for item in loaded], bank + "_scale"
                )
                out[bank + "_scale2"] = _stack_scale2(
                    [item[2] for item in loaded], bank + "_scale2"
                )
    else:
        for name in (
            "moe_route", "moe_route_scale", "moe_route_scale2",
            "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
            "moe_shared_down_proj",
            "moe_shared_gate_proj_scale", "moe_shared_gate_proj_scale2",
            "moe_shared_up_proj_scale", "moe_shared_up_proj_scale2",
            "moe_shared_down_proj_scale", "moe_shared_down_proj_scale2",
        ):
            out[name] = None

    if with_experts:
        if not with_moe:
            raise ValueError("routed experts require with_moe=True")
        def fill_expert_bank(kind: str, k: int, out_name: str):
            """Allocate once and fill layer-by-layer; never hold list + stack."""
            bank = None
            for index, layer in enumerate(layer_ids):
                data = np.asarray(
                    _tensor(tensors, f"blk.{layer}.ffn_{kind}.weight").data
                )
                packed, scales = _expert_nvfp4(data, k)
                if bank is None:
                    shape = (len(layer_ids), *packed.shape)
                    scale_shape = (len(layer_ids), *scales.shape)
                    bank = torch.empty(shape, dtype=packed.dtype)
                    scale = torch.empty(scale_shape, dtype=scales.dtype)
                bank[index].copy_(packed)
                scale[index].copy_(scales)
                del packed, scales, data
            out[out_name] = bank
            out[out_name + "_scale"] = scale

        if meta:
            for kind, k, out_name in (
                ("gate_up_exps", ACTIVE.hidden_size, "moe_expert_gate_up"),
                ("down_exps", ACTIVE.moe_intermediate_size, "moe_expert_down"),
            ):
                experts, channels, logical_k = _shape(
                    f"blk.0.ffn_{kind}.weight"
                )
                packed_width = logical_k // 2
                out[out_name] = torch.empty(
                    (len(layer_ids), experts, channels, packed_width),
                    dtype=torch.float4_e2m1fn_x2,
                )
                out[out_name + "_scale"] = torch.empty(
                    (len(layer_ids), experts, channels, logical_k // 16),
                    dtype=torch.float8_e4m3fn,
                )
        else:
            fill_expert_bank("gate_up_exps", ACTIVE.hidden_size, "moe_expert_gate_up")
            fill_expert_bank("down_exps", ACTIVE.moe_intermediate_size, "moe_expert_down")
        gate_scale2 = torch.empty(
            (len(layer_ids), ACTIVE.num_experts, 2), dtype=torch.float32)
        down_scale2 = torch.empty(
            (len(layer_ids), ACTIVE.num_experts), dtype=torch.float32)
        for index, layer in enumerate(layer_ids):
            value = _f32(tensors, f"blk.{layer}.ffn_gate_up_exps.scale")
            gate_scale2[index, :, 0] = value
            gate_scale2[index, :, 1] = value
            down_scale2[index] = _f32(tensors, f"blk.{layer}.ffn_down_exps.scale")
        out["moe_expert_gate_up_scale2"] = gate_scale2
        out["moe_expert_down_scale2"] = down_scale2
    else:
        for name in (
            "moe_expert_gate_up", "moe_expert_gate_up_scale",
            "moe_expert_gate_up_scale2", "moe_expert_down",
            "moe_expert_down_scale", "moe_expert_down_scale2",
        ):
            out[name] = None

    if with_head:
        out["final_hc_norm"] = _zero_centered(tensors, "output_hc_norm.weight")
        for bank, source in (
            ("final_hc_down", "output_hc_down"),
            ("final_hc_up", "output_hc_up"),
            ("lm_head", "output"),
        ):
            weight, scale, scale2 = _dense_weight(
                tensors, f"{source}.weight", meta=meta
            )
            out[bank] = weight
            out[bank + "_scale"] = scale
            out[bank + "_scale2"] = scale2
        if ACTIVE.ple_layer_id in layer_ids:
            for bank, source in (
                ("ple_key", f"blk.{ACTIVE.ple_layer_id}.ple_key"),
                ("ple_value", f"blk.{ACTIVE.ple_layer_id}.ple_value"),
            ):
                weight, scale, scale2 = _dense_weight(
                    tensors, f"{source}.weight", meta=meta
                )
                out[bank] = weight
                out[bank + "_scale"] = scale
                out[bank + "_scale2"] = scale2
            ple = ACTIVE.ple_layer_id
            out["ple_norm_key"] = _zero_centered(tensors, f"blk.{ple}.ple_norm_key.weight")
            out["ple_norm_query"] = _zero_centered(tensors, f"blk.{ple}.ple_norm_query.weight")
            out["ple_norm_conv"] = _zero_centered(tensors, f"blk.{ple}.ple_norm_conv.weight")
            out["ple_conv"] = _bf16(
                tensors, f"blk.{ple}.ple_conv1d.weight"
            ).reshape(ACTIVE.hc_width, 1, 4)
        else:
            for name in (
                "ple_key", "ple_value", "ple_norm_key", "ple_norm_query",
                "ple_norm_conv", "ple_conv", "ple_key_scale",
                "ple_key_scale2", "ple_value_scale", "ple_value_scale2",
            ):
                out[name] = None
    else:
        for name in (
            "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
            "ple_key", "ple_value", "ple_norm_key", "ple_norm_query",
            "ple_norm_conv", "ple_conv", "final_hc_down_scale",
            "final_hc_down_scale2", "final_hc_up_scale", "final_hc_up_scale2",
            "lm_head_scale", "lm_head_scale2", "ple_key_scale",
            "ple_key_scale2", "ple_value_scale", "ple_value_scale2",
        ):
            out[name] = None
    out["_has_all_blocks"] = has_all_blocks
    return out


__all__ = ["load_runtime_weights"]
