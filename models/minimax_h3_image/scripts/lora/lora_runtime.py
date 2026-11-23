"""AX8860 device bindings built from the pure-NumPy LoRA mapper."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from lora.host import load_request
from lora.safetensors_np import bf16_bits_to_f32, f32_to_bf16_bits

PROJECTION_SHAPES = {
    "qkv": ((64, 5376), (21504, 64)),
    "out": ((64, 7168), (5376, 64)),
    "fc1": ((64, 5376), (28672, 64)),
    "fc2": ((64, 14336), (5376, 64)),
}
REFINER_NAMES = ("norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2")


def _bf16(value: np.ndarray, device) -> torch.Tensor:
    contiguous = np.ascontiguousarray(value)
    if contiguous.dtype == np.uint16:
        tensor = torch.from_numpy(contiguous).view(torch.bfloat16)
    else:
        tensor = torch.from_numpy(contiguous.astype(np.float32, copy=False)).to(torch.bfloat16)
    return tensor.to(device=device).contiguous()


def _f32(bits: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(bf16_bits_to_f32(bits))).to(torch.float32)


@dataclass
class LoraBinding:
    loras: tuple[str, ...]
    scales: tuple[float, ...]
    device: torch.device
    zeros: dict[str, torch.Tensor]
    blocks: dict[int, dict[str, torch.Tensor]]
    refiner_stack: tuple[tuple[torch.Tensor, ...], ...]
    refiner_final_norm: torch.Tensor
    host_proj_in: torch.Tensor
    host_proj_in_bias: torch.Tensor
    host_context: torch.Tensor
    host_context_bias: torch.Tensor
    final_norm: torch.Tensor | None
    pdd: dict[int, tuple[torch.Tensor, torch.Tensor]] | None
    storage: torch.Tensor
    merged_targets: tuple[str, ...]
    consumed_targets: tuple[str, ...]
    load_seconds: float
    upload_seconds: float
    bytes: int
    content_key: str

    def factors(self, index: int) -> dict[str, torch.Tensor]:
        return self.blocks.get(index, self.zeros)

    def summary(self) -> dict:
        return {
            "loras": list(self.loras),
            "scales": list(self.scales),
            "merged_targets": list(self.merged_targets),
            "blocks": sorted(self.blocks),
            "rank": 64,
            "bytes": self.bytes,
            "load_seconds": round(self.load_seconds, 4),
            "upload_seconds": round(self.upload_seconds, 4),
            "content_key": self.content_key,
        }


def content_key(paths: Iterable[str | Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        digest.update(path.name.encode())
    return digest.hexdigest()[:32]


def build_binding(
    paths: Iterable[str | Path],
    scales: Iterable[float],
    base_shared: dict[str, np.ndarray],
    device: torch.device,
) -> LoraBinding:
    """Map a request's LoRAs and upload all touched factors/buffers to CMM."""
    paths = tuple(str(path) for path in paths)
    scales = tuple(float(scale) for scale in scales)
    load_t0 = time.time()
    overlay = load_request(paths, scales, base_shared)
    load_seconds = time.time() - load_t0
    unsupported = [
        target
        for target in overlay.merged_targets
        if target.startswith(("time_embedder", "norm_out")) or target.endswith(".adaln")
    ]
    if unsupported:
        raise NotImplementedError(
            "time/AdaLN LoRA needs the six-table rematerialization path, which is not "
            f"wired into this runtime: {sorted(unsupported)}"
        )

    upload_t0 = time.time()
    segments: list[tuple[str, int | None, str, str, tuple[int, ...]]] = []
    arrays: list[np.ndarray] = []
    total_elements = 0
    for projection, (a_shape, b_shape) in PROJECTION_SHAPES.items():
        for role, shape in (("a", a_shape), ("b", b_shape)):
            array = np.zeros(shape, dtype=np.uint16)
            segments.append(("zero", None, projection, role, shape))
            arrays.append(array)
            total_elements += array.size
    for index, factors in overlay.blocks.items():
        for projection, (a, b) in factors.items():
            for role, array in (("a", a), ("b", b)):
                bits = f32_to_bf16_bits(array)
                segments.append(("block", index, projection, role, tuple(array.shape)))
                arrays.append(bits)
                total_elements += bits.size

    host_storage = np.empty(total_elements, dtype=np.uint16)
    offset = 0
    for array in arrays:
        host_storage[offset : offset + array.size] = array.reshape(-1)
        offset += array.size
    storage = torch.from_numpy(host_storage).view(torch.bfloat16).to(device=device).contiguous()

    zeros = {}
    blocks: dict[int, dict[str, torch.Tensor]] = {}
    offset = 0
    for kind, index, projection, role, shape in segments:
        count = int(np.prod(shape, dtype=np.int64))
        value = storage.narrow(0, offset, count).view(shape)
        offset += count
        if kind == "zero":
            zeros[f"lora_{role}_{projection}"] = value
        else:
            blocks.setdefault(index, {})[f"lora_{role}_{projection}"] = value
    for index in overlay.blocks:
        for projection in PROJECTION_SHAPES:
            for role in ("a", "b"):
                blocks[index].setdefault(
                    f"lora_{role}_{projection}", zeros[f"lora_{role}_{projection}"]
                )

    refiner_stack = tuple(
        tuple(_bf16(overlay.shared[f"refiner.{index}.{name}"], device) for name in REFINER_NAMES)
        for index in range(2)
    )
    refiner_final_norm = _bf16(overlay.shared["refiner.final_norm"], device)

    def host_bits(key: str) -> np.ndarray:
        return overlay.shared[key]

    proj_key = "proj_in.weight"
    context_key = "context.weight"
    host_proj_in = torch.from_numpy(bf16_bits_to_f32(host_bits(proj_key))).to(torch.float32)
    host_context = torch.from_numpy(bf16_bits_to_f32(host_bits(context_key))).to(torch.float32)
    host_proj_in_bias = torch.from_numpy(
        bf16_bits_to_f32(overlay.shared["proj_in.bias"])
    ).to(torch.float32)
    host_context_bias = torch.from_numpy(
        bf16_bits_to_f32(overlay.shared["context.bias"])
    ).to(torch.float32)

    final_norm = None
    pdd = None
    if any(target == "final.norm" for target in overlay.merged_targets):
        final_norm = _bf16(overlay.shared["final.norm"], device)
    if any(target.startswith("pdd.") for target in overlay.merged_targets):
        pdd = {
            index: (
                _bf16(overlay.shared[f"pdd.{index}.weight"], device),
                _bf16(overlay.shared[f"pdd.{index}.bias"], device),
            )
            for index in range(6)
        }
    upload_seconds = time.time() - upload_t0
    total_bytes = storage.numel() * storage.element_size()
    return LoraBinding(
        loras=paths,
        scales=scales,
        device=device,
        zeros=zeros,
        blocks=blocks,
        refiner_stack=refiner_stack,
        refiner_final_norm=refiner_final_norm,
        host_proj_in=host_proj_in,
        host_proj_in_bias=host_proj_in_bias,
        host_context=host_context,
        host_context_bias=host_context_bias,
        final_norm=final_norm,
        pdd=pdd,
        storage=storage,
        merged_targets=tuple(overlay.merged_targets),
        consumed_targets=tuple(overlay.consumed_targets),
        load_seconds=load_seconds,
        upload_seconds=upload_seconds,
        bytes=total_bytes,
        content_key=content_key(paths),
    )
