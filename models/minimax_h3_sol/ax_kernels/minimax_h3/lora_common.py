"""Shared BF16 LoRA data structures, AX8860 DSL on-chip primitives, and weight utilities.

Supports runtime BF16 LoRA side-branch adaptation (``y += scale * ((x @ A^T) @ B^T)``)
for both LTX-2.5 22B AudioVideo DiT (Stage 2) and MiniMax-H3 Joint AV DiT (Stage 1)
across BF16, Block FP8, MXFP8, and NVFP4 base weights, as well as offline BF16 merge
and upstream checkpoint key normalization.

All LoRA weights (``a``, ``b``) and the effective ``scale`` scalar are passed as
runtime DDR tensors (strictly ``const_inputs=[]``). Wide ranks (up to ``R=512+``) are
handled via bounded ``r_tile`` streaming so per-core OCM stays well under the 7 MiB
AX8860 hardware limit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from .projection import project_runtime_weight as _project
from .runtime import ensure_brun_session

LORA_RANK_TILE = 128
LORA_STANDALONE_ROW_TILE = 256


def _publish_for_readers(tensor, core_num: int):
    if core_num > 1:
        axd.pub(tensor)
        axd.sub(tensor)


def _require_bf16(name: str, tensor: torch.Tensor, shape=None) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
        dtype = getattr(tensor, "dtype", None)
        raise ValueError(f"{name} must be a BF16 tensor, got dtype={dtype}")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")


def _check_same_device(reference: torch.Tensor, **tensors: Optional[torch.Tensor]) -> None:
    for name, tensor in tensors.items():
        if tensor is not None and tensor.device != reference.device:
            raise ValueError(f"{name} resides on {tensor.device}, expected {reference.device}")


# Upstream FastVideo DenseLoRAPatch key suffixes (fastvideo/models/loader/lora_patch.py).
_H3_DENSE_ADDITIVE_SUFFIXES = (".diff_b", ".diff")
_H3_DENSE_REPLACEMENT_SUFFIXES = (".set_weight",)
_H3_ADAPTER_NAME_INFIX = re.compile(r"\.(lora_[AB])\.[^.]+\.weight$")
_H3_LOW_RANK_ALIASES = ((".lora_down", ".lora_A"), (".lora_up", ".lora_B"))


@dataclass
class Bf16LoRAWeight:
    """Runtime BF16 low-rank adapter weights for one Linear projection.

    Attributes:
        a: Down-projection matrix ``[rank, in_features]`` in BF16.
        b: Up-projection matrix ``[out_features, rank]`` in BF16.
        scale: Effective scalar multiplier ``strength * (alpha / rank)``. May be a
            Python float or a 1-element FP32/BF16 tensor; converted to a 1-element
            FP32 runtime tensor on ``a.device`` during kernel launch so changing
            LoRA strength never triggers recompilation.
    """

    a: torch.Tensor
    b: torch.Tensor
    scale: float | torch.Tensor = 1.0

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.b.shape[0])


def _scalar_scale_tensor(scale: float | torch.Tensor, device: torch.device, name: str) -> torch.Tensor:
    """Convert a Python float or 1-element tensor into a contiguous FP32 ``[1]`` tensor."""
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1:
            raise ValueError(f"{name}.scale tensor must have 1 element, got shape {tuple(scale.shape)}")
        s_t = scale.reshape(1).to(device=device, dtype=torch.float32).contiguous()
        if s_t.device.type == "cpu" and not bool(torch.isfinite(s_t).all()):
            raise ValueError(f"{name}.scale must be finite")
        return s_t
    val = float(scale)
    if not math.isfinite(val):
        raise ValueError(f"{name}.scale must be finite, got {val}")
    return torch.tensor([val], dtype=torch.float32, device=device)


def validate_bf16_lora_weight(
    name: str,
    lora: Optional[Bf16LoRAWeight],
    logical_shape: tuple[int, int],
    *,
    device: Optional[torch.device] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Validate an optional ``Bf16LoRAWeight`` against ``(out_features, in_features)``.

    Returns contiguous ``(a, b, scale_f32_1)`` ready for AX8860 DSL runtime binding,
    or ``(None, None, None)`` when ``lora`` is ``None``.
    """
    if lora is None:
        return None, None, None
    if not isinstance(lora, Bf16LoRAWeight):
        raise TypeError(f"{name} must be a Bf16LoRAWeight or None, got {type(lora).__name__}")
    out_features, in_features = logical_shape
    a_c = lora.a.contiguous()
    b_c = lora.b.contiguous()
    if a_c.ndim != 2 or b_c.ndim != 2:
        raise ValueError(f"{name} A/B must be 2D, got A={tuple(a_c.shape)} B={tuple(b_c.shape)}")
    rank = int(a_c.shape[0])
    if rank <= 0:
        raise ValueError(f"{name} rank must be positive, got {rank}")
    _require_bf16(f"{name}.a", a_c, (rank, in_features))
    _require_bf16(f"{name}.b", b_c, (out_features, rank))
    if a_c.device != b_c.device:
        raise ValueError(f"{name}.a ({a_c.device}) and {name}.b ({b_c.device}) must reside on the same device")
    if device is not None and a_c.device != device:
        raise ValueError(f"{name} resides on {a_c.device}, expected {device}")
    scale_t = _scalar_scale_tensor(lora.scale, a_c.device, name)
    return a_c, b_c, scale_t


def concat_bf16_loras(
    loras: Sequence[Bf16LoRAWeight],
    *,
    pad_rank_to: Optional[int] = None,
) -> Bf16LoRAWeight:
    """Fold multiple BF16 LoRAs into one rank-concatenated ``Bf16LoRAWeight``.

    Each adapter's scalar ``scale`` is folded into its ``B`` factor in FP32 before
    converting back to BF16 so the merged adapter uses ``scale=1.0`` and executes in a
    single runtime side-branch pass. Optional ``pad_rank_to`` zero-pads the combined
    rank up to a fixed compile-cache bucket (e.g. 64 / 128 / 256 / 512).
    """
    if not loras:
        raise ValueError("concat_bf16_loras requires at least one Bf16LoRAWeight")
    first = loras[0]
    in_features = first.in_features
    out_features = first.out_features
    device = first.a.device
    a_parts: list[torch.Tensor] = []
    b_parts: list[torch.Tensor] = []
    for idx, item in enumerate(loras):
        a_c, b_c, s_t = validate_bf16_lora_weight(f"loras[{idx}]", item, (out_features, in_features), device=device)
        assert a_c is not None and b_c is not None and s_t is not None
        a_parts.append(a_c)
        b_scaled = (b_c.float() * s_t.reshape(1, 1)).to(dtype=torch.bfloat16)
        b_parts.append(b_scaled)
    a_cat = torch.cat(a_parts, dim=0).contiguous()
    b_cat = torch.cat(b_parts, dim=1).contiguous()
    total_rank = int(a_cat.shape[0])
    if pad_rank_to is not None:
        if pad_rank_to < total_rank:
            raise ValueError(f"pad_rank_to ({pad_rank_to}) must be >= combined rank ({total_rank})")
        if pad_rank_to > total_rank:
            pad_r = pad_rank_to - total_rank
            a_cat = torch.cat(
                [a_cat, torch.zeros((pad_r, in_features), dtype=torch.bfloat16, device=device)], dim=0
            ).contiguous()
            b_cat = torch.cat(
                [b_cat, torch.zeros((out_features, pad_r), dtype=torch.bfloat16, device=device)], dim=1
            ).contiguous()
    return Bf16LoRAWeight(a=a_cat, b=b_cat, scale=1.0)


_LTX_MODEL_PREFIXES = ("model.diffusion_model.", "base_model.model.", "diffusion_model.")


def normalize_ltx_lora_key(key: str) -> str:
    """Normalize an LTX-2.5 LoRA key (Comfy, Diffusers, and PEFT conventions).

    Strips leading ``model.diffusion_model.``, ``base_model.model.``, or
    ``diffusion_model.`` prefixes, maps ``.lora_down``/``.lora_up`` to
    ``.lora_A``/``.lora_B``, collapses PEFT adapter-name infixes
    (e.g. ``.lora_A.default.weight`` -> ``.lora_A.weight``), and normalizes
    ``.alpha`` -> ``.lora_alpha``.
    """
    name = key
    for prefix in _LTX_MODEL_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if "diffusion_model." in name:
        name = name.replace("diffusion_model.", "")
    for alias, canonical in _H3_LOW_RANK_ALIASES:
        name = name.replace(alias + ".", canonical + ".")
        if name.endswith(alias):
            name = name[: -len(alias)] + canonical
    name = _H3_ADAPTER_NAME_INFIX.sub(r".\1.weight", name)
    if name.endswith(".alpha"):
        name = name[: -len(".alpha")] + ".lora_alpha"
    return name


def normalize_h3_lora_key(key: str) -> Optional[str]:
    """Normalize a MiniMax-H3 LoRA key to ``<module>.lora_A|lora_B|lora_alpha``.

    Returns ``None`` for non-low-rank dense payloads (``.diff``, ``.diff_b``,
    ``.set_weight`` such as VSA ``to_gate_compress``, and ``.dora_scale``), matching
    FastVideo's ``fastvideo/models/loader/lora_patch.py:normalize_lora_key``.
    """
    if (
        key.endswith(_H3_DENSE_ADDITIVE_SUFFIXES)
        or key.endswith(_H3_DENSE_REPLACEMENT_SUFFIXES)
        or key.endswith(".dora_scale")
    ):
        return None
    name = key.replace("diffusion_model.", "")
    for alias, canonical in _H3_LOW_RANK_ALIASES:
        name = name.replace(alias + ".", canonical + ".")
        if name.endswith(alias):
            name = name[: -len(alias)] + canonical
    name = _H3_ADAPTER_NAME_INFIX.sub(r".\1.weight", name)
    if name.endswith(".alpha"):
        name = name[: -len(".alpha")] + ".lora_alpha"
    return name


def resolve_ref2va_lora_scale(
    rank: int,
    declared_alpha: Optional[float],
    *,
    strength: float = 1.0,
) -> float:
    """Preserve Sol-H3-Spark Ref2VA's exact ``alpha=8 / rank=128`` scaling contract.

    Mirrors ``Sol-H3-Spark/runtime/stage1_ops/tasks.py:ref_lora_alpha`` so missing
    per-tensor alpha keys never silently drift to unit scaling (16x error).
    """
    if rank != 128 or declared_alpha not in (None, 8, 8.0):
        raise RuntimeError(f"Ref2VA adapter must retain native rank128/alpha8, got rank={rank}, alpha={declared_alpha}")
    return (8.0 / 128.0) * float(strength)


def classify_h3_lora_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """Split a MiniMax-H3 adapter state_dict into low-rank vs ``DenseLoRAPatch`` buckets.

    Separates:
      * ``low_rank``: normalized ``.lora_A.weight`` / ``.lora_B.weight`` / ``.lora_alpha``;
      * ``dense_additive``: ``.diff`` / ``.diff_b`` additive parameter deltas;
      * ``dense_replacement``: ``.set_weight`` whole-parameter replacements (e.g.
        50-layer VSA ``to_gate_compress`` BF16 weights).
    """
    low_rank: dict[str, torch.Tensor] = {}
    dense_additive: dict[str, torch.Tensor] = {}
    dense_replacement: dict[str, torch.Tensor] = {}
    for raw_key, tensor in state_dict.items():
        if raw_key.endswith(_H3_DENSE_ADDITIVE_SUFFIXES):
            dense_additive[raw_key.replace("diffusion_model.", "")] = tensor
        elif raw_key.endswith(_H3_DENSE_REPLACEMENT_SUFFIXES):
            dense_replacement[raw_key.replace("diffusion_model.", "")] = tensor
        else:
            norm = normalize_h3_lora_key(raw_key)
            if norm is not None:
                low_rank[norm] = tensor
    return {
        "low_rank": low_rank,
        "dense_additive": dense_additive,
        "dense_replacement": dense_replacement,
    }


def merge_bf16_lora_weight(base_weight: torch.Tensor, lora: Bf16LoRAWeight) -> torch.Tensor:
    """Offline/load-time BF16 merge: ``W_base + scale * (B @ A)`` (accumulated in FP32)."""
    if base_weight.ndim != 2:
        raise ValueError(f"base_weight must be 2D, got {tuple(base_weight.shape)}")
    a_c, b_c, s_t = validate_bf16_lora_weight(
        "lora", lora, (int(base_weight.shape[0]), int(base_weight.shape[1])), device=base_weight.device
    )
    assert a_c is not None and b_c is not None and s_t is not None
    scale_val = float(s_t.item())
    merged = base_weight.float() + scale_val * (b_c.float() @ a_c.float())
    return merged.to(dtype=torch.bfloat16).contiguous()


def lora_delta_reference(x: torch.Tensor, lora: Bf16LoRAWeight) -> torch.Tensor:
    """Deterministic FP32 reference for ``scale * ((x @ A^T) @ B^T)``."""
    scale_val = float(lora.scale.item()) if isinstance(lora.scale, torch.Tensor) else float(lora.scale)
    h = x.float() @ lora.a.float().T
    return (scale_val * (h @ lora.b.float().T)).to(dtype=torch.float32)


def _lora_scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _lora_range_indices(tile_idx, *, start_offset: int, tile_size: int, prefix: str):
    """Build ``[tile_size]`` UINT32 indices ``start_offset + tile_idx * tile_size + arange(tile_size)``."""
    stride = _lora_scalar_i32(tile_size, f"{prefix}_stride")
    base_off = _lora_scalar_i32(start_offset, f"{prefix}_start_off")
    lane = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.uint32), prefix=f"{prefix}_lane")
    # mul/add/cast/add: scalar tile_idx INT32 -> [tile_size] UINT32 row indices.
    off_i32 = ax.dsl.add(ax.dsl.mul(tile_idx, stride, output_dtype=ax.int32), base_off, output_dtype=ax.int32)
    off_u32 = ax.dsl.cast(off_i32, dtype=ax.uint32)
    return ax.dsl.add(lane, off_u32, output_dtype=ax.uint32)


def ocm_project_lora_h_bf16(
    x_ocm,
    lora_a_ddr,
    scale_ocm,
    *,
    core_id: int,
    core_num: int,
    use_shocm: bool = True,
    tag: str = "lora_h",
):
    """Compute scaled low-rank hidden ``h = scale * (x_ocm @ A^T)`` in OCM or SHOCM.

    ``x_ocm`` is ``[rows, IC]`` BF16 (in OCM or SHOCM) and ``lora_a_ddr`` is
    ``[R, IC]`` BF16 in DDR. When ``use_shocm=True``, ``core_num > 1``, and
    ``R % core_num == 0``, each core projects only its ``R // core_num`` slice of
    ``lora_a_ddr`` (cutting DDR reads of ``A`` by ``core_num``x) and publishes the
    compact ``[rows, R]`` BF16 buffer in ``SHARED_OCM`` within the same CFG block.
    """
    rows = x_ocm.shape[0]
    rank = lora_a_ddr.shape[0]
    if use_shocm and core_num > 1 and rank % core_num == 0:
        r_per_core = rank // core_num
        r0 = core_id * r_per_core
        r1 = r0 + r_per_core
        h_shared = ax.dsl.create_tensor((rows, rank), ax.bf16, ax.MemoryType.SHARED_OCM, name=tag)
        # matmul (project_runtime_weight): x_ocm [rows,IC] BF16 @ A[r0:r1]^T [r_pc,IC] BF16 -> h_local BF16.
        h_local = _project(x_ocm, lora_a_ddr[r0:r1, :], (rows, r_per_core))
        # mul: h_local [rows,r_pc] BF16, scale_ocm [1] FP32 -> h_shared[:,r0:r1] [rows,r_pc] BF16.
        ax.dsl.mul(h_local, scale_ocm, output_dtype=ax.bf16, r=h_shared[:, r0:r1])
        _publish_for_readers(h_shared, core_num)
        return h_shared

    # matmul (project_runtime_weight): x_ocm [rows,IC] BF16 @ A^T [R,IC] BF16 -> h_raw [rows,R] BF16.
    h_raw = _project(x_ocm, lora_a_ddr, (rows, rank))
    # mul: h_raw [rows,R] BF16, scale_ocm [1] FP32 -> h_scaled [rows,R] BF16.
    return ax.dsl.mul(h_raw, scale_ocm, output_dtype=ax.bf16)


def ocm_add_lora_from_h_bf16(
    h_ocm,
    lora_b_ddr,
    oc_slice: slice,
    target_ocm,
    *,
    r_tile: int = LORA_RANK_TILE,
):
    """Accumulate ``h_ocm @ B[oc_slice, :]^T`` into ``target_ocm`` in bounded ``r_tile`` waves."""
    rows, rank = h_ocm.shape
    local_oc = oc_slice.stop - oc_slice.start
    for r0 in range(0, rank, r_tile):
        r1 = min(r0 + r_tile, rank)
        # matmul (project_runtime_weight): h_ocm[:,r0:r1] [rows,r_len] BF16 @ B[oc,r0:r1]^T -> target_ocm (+=).
        _project(
            h_ocm[:, r0:r1],
            lora_b_ddr[oc_slice, r0:r1],
            (rows, local_oc),
            result=target_ocm,
            output_add_assign=True,
        )
    return target_ocm


def ocm_add_lora_bf16(
    x_ocm,
    lora_a_ddr,
    lora_b_ddr,
    scale_ocm,
    oc_slice: slice,
    target_ocm,
    *,
    core_id: int = 0,
    core_num: int = 1,
    r_tile: int = LORA_RANK_TILE,
    use_shocm: bool = False,
    in_range_loop: bool = False,
    tag: str = "lora_oc",
):
    """In-place add ``scale * ((x_ocm @ A^T) @ B[oc_slice]^T)`` to ``target_ocm`` in OCM.

    Streams over ``rank`` in bounded ``r_tile`` blocks so wide ranks (e.g. ``R=256/512``)
    never materialize a full ``[R, IC]`` weight matrix in OCM. When ``use_shocm=True``
    and ``r_len % core_num == 0`` (with ``core_num > 1``), 4 cores split ``A`` reads
    across ``r_tile`` and exchange the compact ``[rows, r_len]`` BF16 hidden tile via
    same-block ``SHARED_OCM`` ``pub``/``sub``. Pass ``in_range_loop=True`` when invoked
    inside ``ax.dsl.range`` so a post-read release ``pub``/``sub`` prevents a fast core
    from overwriting ``h_tile`` on the next loop iteration before slower peers finish.
    """
    rows = x_ocm.shape[0]
    rank = lora_a_ddr.shape[0]
    local_oc = oc_slice.stop - oc_slice.start
    for r0 in range(0, rank, r_tile):
        r1 = min(r0 + r_tile, rank)
        r_len = r1 - r0
        used_shocm = bool(use_shocm and core_num > 1 and r_len % core_num == 0)
        if used_shocm:
            r_pc = r_len // core_num
            rc0 = core_id * r_pc
            rc1 = rc0 + r_pc
            h_tile = ax.dsl.create_tensor((rows, r_len), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_r{r0}")
            # matmul (project_runtime_weight): x_ocm [rows,IC] BF16 @ A[r0+rc0:r0+rc1]^T -> h_part BF16.
            h_part = _project(x_ocm, lora_a_ddr[r0 + rc0 : r0 + rc1, :], (rows, r_pc))
            # mul: h_part [rows,r_pc] BF16, scale_ocm [1] FP32 -> h_tile[:,rc0:rc1] BF16.
            ax.dsl.mul(h_part, scale_ocm, output_dtype=ax.bf16, r=h_tile[:, rc0:rc1])
            _publish_for_readers(h_tile, core_num)
        else:
            # matmul (project_runtime_weight): x_ocm [rows,IC] BF16 @ A[r0:r1]^T -> h_raw [rows,r_len] BF16.
            h_raw = _project(x_ocm, lora_a_ddr[r0:r1, :], (rows, r_len))
            # mul: h_raw [rows,r_len] BF16, scale_ocm [1] FP32 -> h_tile [rows,r_len] BF16.
            h_tile = ax.dsl.mul(h_raw, scale_ocm, output_dtype=ax.bf16)
        # matmul (project_runtime_weight): h_tile [rows,r_len] BF16 @ B[oc,r0:r1]^T -> target_ocm (+=).
        _project(
            h_tile,
            lora_b_ddr[oc_slice, r0:r1],
            (rows, local_oc),
            result=target_ocm,
            output_add_assign=True,
        )
        if used_shocm and in_range_loop:
            # Prevent WAR overwrite on the next ax.dsl.range iteration before peers finish reading h_tile.
            _publish_for_readers(h_tile, core_num)
    return target_ocm


def shocm_ic_sharded_add_lora_bf16(
    x_local_ocm,
    lora_a_ddr,
    lora_b_ddr,
    scale_ocm,
    target_ocm,
    *,
    ic_slice: slice,
    oc_slice: slice,
    core_id: int,
    core_num: int,
    r_tile: int = LORA_RANK_TILE,
    in_range_loop: bool = False,
    tag: str = "lora_ic",
):
    """In-place add BF16 LoRA for an IC-sharded private-OCM activation ``x_local_ocm``.

    Designed for on-chip FFN FC2 (both LTX-2.5 GELU-tanh FFN and MiniMax-H3 SwiGLU FFN)
    where each core holds only ``x_local_ocm [rows, IC_per_core]`` in private OCM with
    zero DDR workspace. Streams ``rank`` in ``r_tile`` slices, exchanges partial
    ``[core_num, rows, r_len]`` BF16 sums via same-block ``SHARED_OCM`` ``pub``/``sub``,
    reduces across cores in FP32 with ``scale_ocm``, and accumulates locally into
    ``target_ocm [rows, OC_per_core]``.
    """
    rows = x_local_ocm.shape[0]
    rank = lora_a_ddr.shape[0]
    local_oc = oc_slice.stop - oc_slice.start
    for r0 in range(0, rank, r_tile):
        r1 = min(r0 + r_tile, rank)
        r_len = r1 - r0
        # matmul (project_runtime_weight): x_local [rows,IC_pc] BF16 @ A[r0:r1,ic_slice]^T -> h_part BF16.
        h_part = _project(x_local_ocm, lora_a_ddr[r0:r1, ic_slice], (rows, r_len))
        if core_num > 1:
            h_shocm = ax.dsl.create_tensor(
                (core_num, rows, r_len), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_r{r0}"
            )
            ax.dsl.move(h_part, r=h_shocm[core_id : core_id + 1].reshape(rows, r_len))
            _publish_for_readers(h_shocm, core_num)
            # cast/add: reduce core_num partial sums [core_num,rows,r_len] BF16 -> h_sum [rows,r_len] FP32.
            h_sum = ax.dsl.cast(h_shocm[0:1].reshape(rows, r_len), dtype=ax.fp32)
            for owner in range(1, core_num):
                h_sum = ax.dsl.add(
                    h_sum,
                    ax.dsl.cast(h_shocm[owner : owner + 1].reshape(rows, r_len), dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
            if in_range_loop:
                _publish_for_readers(h_shocm, core_num)
            # mul: h_sum [rows,r_len] FP32, scale_ocm [1] FP32 -> h_scaled [rows,r_len] BF16.
            h_scaled = ax.dsl.mul(h_sum, scale_ocm, output_dtype=ax.bf16)
        else:
            # mul: h_part [rows,r_len] BF16, scale_ocm [1] FP32 -> h_scaled [rows,r_len] BF16.
            h_scaled = ax.dsl.mul(h_part, scale_ocm, output_dtype=ax.bf16)
        # matmul (project_runtime_weight): h_scaled [rows,r_len] BF16 @ B[oc,r0:r1]^T -> target_ocm (+=).
        _project(
            h_scaled,
            lora_b_ddr[oc_slice, r0:r1],
            (rows, local_oc),
            result=target_ocm,
            output_add_assign=True,
        )
    return target_ocm


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LORA_LINEAR_DUMP_PATH", "/tmp/minimax_h3_lora_linear"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def standalone_lora_linear_bf16_kernel(
    x,
    base_out,
    lora_a,
    lora_b,
    lora_scale,
    output,
    row_tile,
    r_tile,
    add_base,
):
    """4-core standalone BF16 LoRA linear delta kernel (``[base_out +] scale * x @ A^T @ B^T``)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and lora_a.dtype == ax.bf16 and lora_b.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, in_features = x.shape
    rank, a_in = lora_a.shape
    out_features, b_rank = lora_b.shape
    assert a_in == in_features and b_rank == rank and output.shape == (tokens, out_features)
    assert out_features % core_num == 0

    oc_per_core = out_features // core_num
    c0 = core_id * oc_per_core
    c1 = c0 + oc_per_core
    oc_slice = slice(c0, c1)
    scale_ocm = ax.dsl.load(lora_scale)
    full_tiles, tail_rows = divmod(tokens, row_tile)

    def _run_tile(x_tile, base_tile, rows_count: int, tag: str, *, in_range_loop: bool):
        if add_base:
            acc = base_tile
        else:
            acc = ax.dsl.zeros((rows_count, oc_per_core), dtype=ax.bf16)
        ocm_add_lora_bf16(
            x_tile,
            lora_a,
            lora_b,
            scale_ocm,
            oc_slice,
            acc,
            core_id=core_id,
            core_num=core_num,
            r_tile=r_tile,
            use_shocm=True,
            in_range_loop=in_range_loop,
            tag=tag,
        )
        return acc

    if full_tiles > 0:
        idx = _lora_scalar_i32(0, "lora_idx")
        start = _lora_scalar_i32(0, "lora_start")
        stop = _lora_scalar_i32(full_tiles, "lora_stop")
        step = _lora_scalar_i32(1, "lora_step")

        def body(tile_idx, output):
            rows = _lora_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="lora_r")
            x_tile = ax.dsl.index_select(x, rows, dim=0)
            base_tile = ax.dsl.index_select(base_out[:, c0:c1], rows, dim=0) if add_base else None
            y_tile = _run_tile(x_tile, base_tile, row_tile, "lora_loop", in_range_loop=True)
            ax.dsl.select_scatter(y_tile, rows, dim=0, r=output[:, c0:c1])
            return output

        ax.dsl.range(idx, start, stop, step, body, output)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x[r0:r1, :])
        base_tile = ax.dsl.load(base_out[r0:r1, c0:c1]) if add_base else None
        y_tile = _run_tile(x_tile, base_tile, tail_rows, "lora_tail", in_range_loop=False)
        ax.dsl.store(y_tile, r=output[r0:r1, c0:c1])
    return output


def run_standalone_lora_linear_bf16(
    x: torch.Tensor,
    lora: Bf16LoRAWeight,
    *,
    base_out: Optional[torch.Tensor] = None,
    core_num: int = 4,
    row_tile: int = LORA_STANDALONE_ROW_TILE,
    r_tile: int = LORA_RANK_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch standalone 4-core BF16 LoRA linear delta (optionally added onto ``base_out``)."""
    if core_num <= 0 or row_tile <= 0 or r_tile <= 0:
        raise ValueError("core_num, row_tile, and r_tile must be positive")
    x_c = x.contiguous()
    if x_c.ndim != 2 or x_c.dtype != torch.bfloat16 or x_c.numel() == 0:
        raise ValueError(f"x must be non-empty BF16 [T, IC], got shape={tuple(x_c.shape)} dtype={x_c.dtype}")
    tokens, in_features = x_c.shape
    out_features = lora.out_features
    if out_features % core_num:
        raise ValueError(f"out_features ({out_features}) must be divisible by core_num ({core_num})")
    a_c, b_c, s_c = validate_bf16_lora_weight("lora", lora, (out_features, in_features), device=x_c.device)
    assert a_c is not None and b_c is not None and s_c is not None

    add_base = base_out is not None
    if add_base:
        base_c = base_out.contiguous()
        _require_bf16("base_out", base_c, (tokens, out_features))
    else:
        base_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)

    out = torch.empty((tokens, out_features), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (tokens, out_features))
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    _check_same_device(x_c, lora_a=a_c, lora_b=b_c, lora_scale=s_c, base_out=base_c, output=out)
    ensure_brun_session()
    standalone_lora_linear_bf16_kernel[core_num](
        x_c,
        base_c,
        a_c,
        b_c,
        s_c,
        out,
        int(min(row_tile, tokens)),
        int(r_tile),
        bool(add_base),
    )
    return out
