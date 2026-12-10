"""Prepared MiniMax-H3 inference weights for a local (not PCIe) AX8860 board."""

import ctypes
import functools
import json
import logging
import math
import os
import re
from pathlib import Path

import torch


def _device_zero_peers():
    try:
        comm = Path("/proc/ax_proc/comm/info").read_text().split("Device 1\n", 1)[0]
    except FileNotFoundError:
        return []
    return sorted(
        match[1]
        for line in comm.splitlines()
        if (match := re.fullmatch(r"\s*\d+\s+0x[\da-f]+\s+(?:\S+\s+)*(\S+)\s+ONLINE(?:\s+.*)?", line, re.I))
    )


def pack_root(device="axera") -> Path | None:
    """Default to direct reads on a local board, not during CPU preparation or PCIe serving."""
    if str(device).partition(":")[0] != "axera":
        return None
    mode = os.environ.get("H3_CMM_DIRECT")
    if mode not in (None, "0", "1"):
        raise ValueError("H3_CMM_DIRECT must be 0 or 1")
    if mode == "0":
        return None
    override = os.environ.get("H3_CMM_WEIGHT_DIR")
    if not override and mode is None and _device_zero_peers() != ["LOC-H", "LOC-S"]:
        return None
    if override:
        root = Path(override)
    else:
        payload = os.environ.get("SGLANG_AXERA_DIT_FP8BLOCK")
        if not payload:
            raise ValueError("set H3_CMM_WEIGHT_DIR or SGLANG_AXERA_DIT_FP8BLOCK to locate the H3 CMM weight pack")
        root = Path(payload).parent / "cmm-weights"
    marker = root / "READY"
    if not marker.is_file() or marker.read_text().strip() != "1":
        raise ValueError(
            f"incomplete or incompatible H3 CMM weight pack: {root}; run prepare_cmm_weights.py or set H3_CMM_DIRECT=0"
        )
    return root


class _Descriptor(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("pa", ctypes.c_uint64),
        ("va", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


@functools.lru_cache(1)
def _native():
    peers = _device_zero_peers()
    if peers != ["LOC-H", "LOC-S"]:
        raise RuntimeError(f"H3 CMM file reads require local-only AXCL, found {peers}")
    native = ctypes.CDLL("/opt/lib/libax_sys.so")
    runtime = ctypes.CDLL("libaxcl_rt.so")
    pointer, size = ctypes.c_void_p, ctypes.c_uint64
    runtime.axclrtMemGetDevAddr.argtypes = [pointer, size, ctypes.POINTER(_Descriptor)]
    native.AX_SYS_Mmap.argtypes = [size, size]
    native.AX_SYS_Mmap.restype = pointer
    native.AX_SYS_Munmap.argtypes = [pointer, size]
    return runtime, native


def read_cmm(path, offset, length, handle):
    """Read into a live, quiescent, uncached AXCL allocation on local device 0."""
    if length == 0:
        return
    runtime, native = _native()
    desc = _Descriptor()
    result = runtime.axclrtMemGetDevAddr(handle, length, ctypes.byref(desc))
    if result or desc.device != 0 or desc.size < length or not desc.pa:
        raise RuntimeError(f"invalid local AXCL allocation (rc={result})")
    with open(path, "rb", buffering=0) as stream:
        if offset < 0 or length < 0 or offset + length > os.fstat(stream.fileno()).st_size:
            raise ValueError(f"weight range outside {path}")
        if native.AX_SYS_Init():
            raise RuntimeError("AX_SYS_Init failed")
        try:
            delta = desc.pa % os.sysconf("SC_PAGE_SIZE")
            addr = native.AX_SYS_Mmap(desc.pa - delta, length + delta)
            if not addr or addr == ctypes.c_void_p(-1).value:
                raise RuntimeError("AX_SYS_Mmap failed")
            try:
                done = 0
                while done < length:
                    chunk = (ctypes.c_ubyte * min(length - done, 8 << 20)).from_address(addr + delta + done)
                    count = os.preadv(stream.fileno(), [chunk], offset + done)
                    if not count:
                        raise EOFError(path)
                    done += count
            finally:
                if native.AX_SYS_Munmap(addr, length + delta):
                    raise RuntimeError("AX_SYS_Munmap failed")
        finally:
            native.AX_SYS_Deinit()


def tensor_header(path):
    with open(path, "rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError(f"invalid safetensors header: {path}")
        return json.loads(stream.read(size)), 8 + size


class FileWeightGroup:
    """A contiguous set of U8 parameters from one block's safetensors data."""

    def __init__(self, path, header, start, names):
        self.path = path
        self.offsets = {}
        entries = sorted((header[key]["data_offsets"], header[key], name) for name, key in names.items())
        first = entries[0][0][0]
        cursor = first
        for (begin, end), entry, name in entries:
            if (
                begin != cursor
                or entry["dtype"] != "U8"
                or end - begin != math.prod(entry["shape"])
                or (begin - first) % 32
            ):
                raise ValueError(f"incompatible FP8 group layout: {path}:{name}")
            self.offsets[name] = begin - first
            cursor = end
        self.offset = start + first
        self.size = cursor - first
        self.host = torch.from_file(str(path), shared=False, size=os.stat(path).st_size, dtype=torch.uint8).narrow(
            0, self.offset, self.size
        )

    def read_into(self, tensor):
        if tensor.nbytes != self.size:
            raise ValueError("incompatible destination for FP8 group")
        torch.axera.current_stream().synchronize()
        read_cmm(self.path, self.offset, self.size, tensor.data_ptr())


def dit_block(path, index, device, layerwise, *, offline_adaln=False):
    from safetensors import safe_open

    header, start = tensor_header(path)
    names = {
        f"blocks.{index}.{module}.weight": key + ".codes"
        for module, key in [("attn.qkv_proj", "qkv"), ("attn.out_proj", "out"), ("mlp.fc1", "fc1"), ("mlp.fc2", "fc2")]
    }
    group = FileWeightGroup(path, header, start, names)
    codes = group.host
    if not layerwise:
        codes = torch.empty(group.size, dtype=torch.uint8, device=device)
        group.read_into(codes)
    weights = {
        key: codes.narrow(0, group.offsets[name], math.prod(header[key]["shape"])).view(header[key]["shape"])
        for name, key in names.items()
    }
    resident = [
        key
        for key in header
        if key in ("norm1", "norm2", "q_norm", "k_norm") or key.endswith((".scales", ".lora_A", ".lora_B"))
    ]
    begin = min(header[key]["data_offsets"][0] for key in resident)
    end = max(header[key]["data_offsets"][1] for key in resident)
    flat = torch.empty(end - begin, dtype=torch.uint8, device=device)
    torch.axera.current_stream().synchronize()
    read_cmm(path, start + begin, end - begin, flat.data_ptr())
    with safe_open(str(path), framework="pt") as source:
        for key in source.keys():
            if key in resident:
                entry = header[key]
                left, right = entry["data_offsets"]
                dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[entry["dtype"]]
                weights[key] = flat[left - begin : right - begin].view(dtype).view(entry["shape"])
            elif key not in weights and not (offline_adaln and key in ("adaln_w", "adaln_b")):
                weights[key] = source.get_tensor(key)
    return weights, group


def air_io(source, name, parse):
    root = pack_root()
    if not root:
        blob = Path(source).read_bytes()
        return parse(blob), {"axmodel_bytes": blob}
    import numpy as np

    metadata = json.loads((root / f"{name}-air.json").read_text())
    if metadata["size"] != os.stat(source).st_size:
        raise ValueError(f"{name} AIR differs from prepared model")
    logging.getLogger(__name__).info("H3 CMM direct: %s AIR (%d bytes)", name, metadata["size"])
    specs = [[(key, tuple(shape), np.dtype(dtype)) for key, shape, dtype in group] for group in metadata["io"]]
    return specs, {"axmodel_path": source, "model_reader": read_cmm}


def write_pack(path, weights):
    """Serialize a prepared tensor tree without pickle, preserving packed dtypes."""
    from safetensors.torch import save_file

    parts = []
    cursor = 0

    def flatten(item):
        nonlocal cursor
        if isinstance(item, torch.Tensor):
            raw = item.detach().contiguous().reshape(-1).view(torch.uint8)
            padding = -cursor % 64
            if padding:
                parts.append(torch.zeros(padding, dtype=torch.uint8))
                cursor += padding
            begin = cursor
            parts.append(raw)
            cursor += raw.numel()
            return {"$tensor": [str(item.dtype).removeprefix("torch."), list(item.shape), begin, cursor]}
        if isinstance(item, dict):
            return {key: flatten(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [flatten(value) for value in item]
        if isinstance(item, (int, bool)):
            return item
        raise TypeError(type(item))

    layout = flatten(weights)
    save_file({"data": torch.cat(parts)}, str(path) + ".tmp", metadata={"h3_layout_v1": json.dumps(layout)})
    os.replace(str(path) + ".tmp", path)


def load_pack(path, device="axera"):
    header, start = tensor_header(path)
    data = header["data"]
    (length,) = data["shape"]
    if data["dtype"] != "U8" or data["data_offsets"] != [0, length] or start + length != os.stat(path).st_size:
        raise ValueError(f"invalid H3 packed weight data: {path}")
    if torch.device(device).type == "cpu":
        from safetensors.torch import load_file

        flat = load_file(str(path))["data"]
    else:
        if torch.device(device).type != "axera":
            raise ValueError(f"unsupported H3 weight device {device}")
        flat = torch.empty(length, dtype=torch.uint8, device=device)
        torch.axera.current_stream().synchronize()
        read_cmm(path, start, length, flat.data_ptr())
        logging.getLogger(__name__).info("H3 CMM direct: %s (%d bytes)", Path(path).name, length)

    def restore(item):
        if isinstance(item, dict) and "$tensor" in item:
            name, shape, begin, end = item["$tensor"]
            dtype = getattr(torch, name)
            if (
                not isinstance(dtype, torch.dtype)
                or any(dim < 0 for dim in shape)
                or not 0 <= begin <= end <= length
                or end - begin != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError(f"invalid {name} tensor in {path}")
            return flat[begin:end].view(dtype).view(shape)
        if isinstance(item, dict):
            return {key: restore(value) for key, value in item.items()}
        if isinstance(item, list):
            return [restore(value) for value in item]
        return item

    return restore(json.loads(header["__metadata__"]["h3_layout_v1"]))
