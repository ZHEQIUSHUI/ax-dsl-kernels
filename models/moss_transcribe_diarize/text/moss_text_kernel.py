"""Whole-depth Qwen3-0.6B dense text prefill kernel for MOSS-Transcribe-Diarize.

4-core MXFP8 runtime-loop prefill (256 rows/page, 28 layers in 7 blocks x 4 phases)
with standard 1D RoPE (theta=1e6) and page-outer BF16 paged KV cache:
    b0_kv shape = [PAGES * L, 2, 256, 8, 128]  (logical [PAGES, L, 2, 256, 8, 128])

Because pages are the outermost dimension, host only needs to allocate
ceil(n_ctx / 256) * L * 1 MiB of CMM at runtime (KV sized dynamically from -c),
while passing indices[p] = p * L and cache_location = [write_page * L, offset].
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.flash_attn import (
    ATTENTION_WEIGHT_NAMES,
    flash_attn_with_kvcache,
)
from sgl_kernel_axera.models.qwen38_27b.mlp import mlp_kernel
from sgl_kernel_axera.models.weights import block_arguments, block_layer, block_stages


PREFILL_ROWS = 256
CTX = 16384
MX_BLOCK = 32
DEFAULT_CONFIG = Path("/data/junda/hf/MOSS-Transcribe-Diarize/config.json")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    context: int = CTX

    @property
    def pages(self) -> int:
        return self.context // PREFILL_ROWS

    def as_dict(self) -> dict:
        value = asdict(self)
        value["pages"] = self.pages
        return value


def load_spec(config_path: str | Path | None = None, *, context: int = CTX) -> ModelSpec:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    root = json.loads(path.read_text())
    config = root.get("text_config", root)
    spec = ModelSpec(
        name="moss_td",
        hidden_size=int(config["hidden_size"]),
        intermediate_size=int(config["intermediate_size"]),
        num_layers=int(config["num_hidden_layers"]),
        num_q_heads=int(config["num_attention_heads"]),
        num_kv_heads=int(config["num_key_value_heads"]),
        head_dim=int(config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]),
        rope_theta=float(config.get("rope_theta", 1_000_000.0)),
        rms_norm_eps=float(config.get("rms_norm_eps", 1e-6)),
        context=int(context),
    )
    assert spec.hidden_size == 1024 and spec.intermediate_size == 3072
    assert spec.num_q_heads == 16 and spec.num_kv_heads == 8 and spec.head_dim == 128
    assert spec.num_layers == 28 and spec.context % PREFILL_ROWS == 0
    return spec


def make_cache(spec: ModelSpec, layers: int) -> torch.Tensor:
    # Page-outer flat view: slot = page * layers + layer_idx
    return torch.zeros(
        (spec.pages * layers, 2, PREFILL_ROWS, spec.num_kv_heads, spec.head_dim),
        dtype=torch.bfloat16,
    )


def make_rope_tables(spec: ModelSpec):
    half = spec.head_dim // 2
    angles = torch.arange(spec.context, dtype=torch.float32)[:, None] / (
        spec.rope_theta
        ** (torch.arange(0, spec.head_dim, 2, dtype=torch.float32) / spec.head_dim)[None, :]
    )
    assert angles.shape[-1] == half
    return angles.cos().contiguous(), angles.sin().contiguous()


def quantize_mxfp8(weight, *, block_size: int = MX_BLOCK):
    if weight.ndim != 2 or weight.shape[1] % block_size:
        raise ValueError("MXFP8 requires a matrix with K divisible by 32")
    values = weight.detach().cpu().float()
    n, k = values.shape
    blocks = values.reshape(n, k // block_size, block_size)
    amax = blocks.abs().amax(dim=-1)
    target = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    exponent = torch.ceil(torch.log2(target))
    encoded = (exponent + 127).clamp(1, 254).to(torch.uint8)
    scale_value = torch.pow(2.0, encoded.float() - 127.0)
    scaled = blocks / scale_value.unsqueeze(-1)
    codes = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k)
    scale = encoded.view(torch.float8_e8m0fnu)
    return codes.contiguous(), scale.contiguous()


@torch.no_grad()
def forward_moss_text_blocks(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    b0_kv,
    output,
    final_norm,
    layout,
    valid_tokens=None,
    **weights,
):
    """Run all decoder layers and unit-weight final RMSNorm in one 4-core AXModel."""
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    stages = block_stages(layout, weights)
    rows, hidden_dim = x.shape
    assert rows == PREFILL_ROWS
    assert hidden_dim == stages[0][2]["w_norm"].shape[-1]
    assert output.shape == x.shape
    assert valid_tokens is not None

    blocks = stages[0][2]["w_norm"].shape[0]
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4, "the fused Qwen3 forward requires four cores"
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    kv_page_rows = int(b0_kv.shape[1]) * int(b0_kv.shape[2]) * int(b0_kv.shape[3])

    hidden = ax.dsl.load(x[:, owned])
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, blocks)

    def body(block_index, hidden):
        current = ax.dsl.create_tensor(
            x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="block_input"
        )
        ax.dsl.move(hidden, r=current[:, owned])
        axd.pub(current)
        axd.sub(current)

        for phase, stage in enumerate(stages):
            (_unused_kv, attention_weights, mlp_weights), banks = block_layer(
                stage, block_index, input_banks
            )
            banks[b0_kv.name] = (b0_kv, (block_index, 4 * kv_page_rows, phase * kv_page_rows))

            activation = ax.dsl.create_tensor(
                x.shape,
                x.dtype,
                ax.MemoryType.SHARED_OCM,
                name=f"attention_handoff_{phase}",
            )
            options = dict(
                attn_output_gate=False,
                partial_rotary_factor=attention_weights["partial_rotary_factor"],
                mrope_section=None,
                mrope_interleaved=False,
                has_mrope=False,
                cache_location=cache_location,
                banks=banks,
                cos_sin_cache=attention_weights.get("cos_sin_cache"),
            )
            args = (
                current.reshape(1, rows, hidden_dim),
                *(attention_weights[name] for name in ATTENTION_WEIGHT_NAMES[:17]),
                position_ids,
                *(attention_weights[name] for name in ATTENTION_WEIGHT_NAMES[17:]),
            )
            flash_attn_with_kvcache.func(
                *args,
                None,
                activation.reshape(1, rows, hidden_dim),
                b0_kv,
                indptr,
                indices,
                None,
                **options,
            )
            axd.pub(activation)
            axd.sub(activation)

            mlp_kernel.func(
                activation.reshape(1, rows, hidden_dim),
                residual=None,
                output=activation.reshape(1, rows, hidden_dim),
                tile_size=[rows],
                residual_buffer=hidden,
                banks=banks,
                **mlp_weights,
            )
            axd.pub(activation)
            axd.sub(activation)
            current = activation

        ax.dsl.move(current[:, owned], r=hidden)
        return (hidden,)

    (result,) = ax.dsl.range(zero, zero, stop, one, body, hidden, unroll_factor=1)

    square_sum_shared = ax.dsl.create_tensor(
        (cores, rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name="final_rms_squares"
    )
    ax.dsl.sum(
        ax.dsl.mul(result, result, output_dtype=ax.fp32),
        dim=-1,
        keepdim=True,
        output_dtype=ax.fp32,
        r=square_sum_shared[core : core + 1].reshape(rows, 1),
    )
    axd.pub(square_sum_shared)
    axd.sub(square_sum_shared)
    square_sum = square_sum_shared[0:1].reshape(rows, 1)
    for other in range(1, cores):
        square_sum = ax.dsl.add(
            square_sum,
            square_sum_shared[other : other + 1].reshape(rows, 1),
            output_dtype=ax.fp32,
        )
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(square_sum, ax.dsl.full((1,), ax.fp32, hidden_dim)),
            ax.dsl.full((1,), ax.fp32, 1e-6),
        )
    )
    normed = ax.dsl.mul(
        ax.dsl.div(result, rms, output_dtype=ax.bf16),
        ax.dsl.load(final_norm[owned]).reshape(1, width),
        output_dtype=ax.bf16,
    )
    row_ids = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32)).reshape(rows, 1)
    valid = ax.dsl.load(valid_tokens).reshape(1, 1)
    keep = ax.dsl.minimum(
        ax.dsl.maximum(ax.dsl.sub(valid, row_ids, output_dtype=ax.fp32), ax.dsl.zeros((1,), ax.fp32)),
        ax.dsl.full((1,), ax.fp32, 1.0),
    )
    normed = ax.dsl.mul(normed, ax.dsl.cast(keep, dtype=ax.bf16), output_dtype=ax.bf16)
    ax.dsl.store(normed, r=output[:, owned])
    return output


def prepare(
    spec: ModelSpec,
    layer_state,
    *,
    final_norm: torch.Tensor,
    cache_path: str | Path,
    run_mode: str = "CRUN",
):
    from qwen3_fidelity import install as install_fidelity

    install_fidelity()
    assert len(layer_state) % 4 == 0
    layout, weights = block_arguments(layer_state, "mlp")
    cache_path = Path(cache_path)
    kernel = ax.builder(
        run_mode=ax.RunMode(run_mode or "CRUN"),
        const_inputs=["layout"],
        enable_cache=True,
        unique_axmodel=True,
        cache_path=cache_path / "prefill256",
        dump_path=cache_path / "prefill256" / "artifacts",
    )(forward_moss_text_blocks)
    return kernel, dict(layout=layout, final_norm=final_norm, **weights)
