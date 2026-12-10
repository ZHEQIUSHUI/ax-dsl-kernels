# Vendored from npu-codebase branch origin/feat/qwen38-qsa-phase1 @ a5069453b7
# Original path: ax-kernels/ax_kernels/models/bank_access.py
# Local adaptation: _select and _linear use ax.dsl.index_select and shift-add
# _integer_scale for compatibility with axnn 6f539383b0 (replacing r48 runtime monkey-patch).
"""Runtime-bank transfers with static tile layouts and dynamic coordinates.

String keys in ``banks`` map storage names to ``(bank, (index, stride, offset))``.
The affine expression selects a layer in physical bank rows. Tuple keys cache
row-index tensors reused by gather/scatter operations. Bounded single-index
DDR reads use DynamicLd. KV page reads may use DescriptorLoad with a static
page stride and a runtime layer base.
"""

import math
import numpy as np
import axnn.dsl as ax
from axnn.dsl import util
from axnn.dsl import parallel as axd


def _integer_scale(x, factor):
    """Multiply unsigned row addresses exactly, including values above 2**24."""
    assert factor >= 0
    if factor == 1:
        return x
    zero = ax.dsl.zeros((1,), ax.uint32)
    if factor == 0:
        return zero
    parts = [
        x if bit == 0 else util.op_convert(
            "elemwise_int",
            {"op": "add", "shift_bit": -bit, "output_dtype": ax.uint32},
            {"x": x, "y": zero},
            {"r": None},
        )
        for bit in range(factor.bit_length())
        if factor & (1 << bit)
    ]
    result = parts[0]
    for part in parts[1:]:
        result = util.op_convert(
            "elemwise_int",
            {"op": "add", "output_dtype": ax.uint32},
            {"x": result, "y": part},
            {"r": None},
        )
    return result


def _select(x, index, *, dim, r, banks, kv_page=False, start_addr=None):
    assert not kv_page and start_addr is None
    if dim < 0:
        dim += x.ndim
    if (
        dim == 0
        and x.ndim == 4
        and x.bit_strides[1] != x.shape[2] * x.bit_strides[2]
    ):
        out = r if r is not None else ax.dsl.create_tensor((index.shape[0], *x.shape[1:]), x.dtype)
        for i in range(x.shape[1]):
            xi = x[:, i : i + 1].reshape(x.shape[0], *x.shape[2:])
            oi = out[:, i : i + 1].reshape(index.shape[0], *x.shape[2:])
            ax.dsl.index_select(xi, index, dim=0, r=oi)
        return out
    return ax.dsl.index_select(x, index, dim=dim, r=r)


def _linear(index, factor, offset, *, exact_float):
    if factor == 1 and isinstance(offset, np.ndarray) and not np.any(offset):
        return index
    if exact_float:
        return util.op_convert(
            "fma_float",
            {"output_dtype": ax.uint32},
            {
                "x": index,
                "y": ax.dsl.full((1,), ax.uint32, factor),
                "z": ax.dsl.from_numpy(offset) if isinstance(offset, np.ndarray) else offset,
            },
            {"r": None},
        )
    base = _integer_scale(index, factor)
    if isinstance(offset, np.ndarray):
        if not np.any(offset):
            return base
        offset = ax.dsl.from_numpy(offset)
    return util.op_convert(
        "elemwise_int",
        {"op": "add", "output_dtype": ax.uint32},
        {"x": base, "y": offset},
        {"r": None},
    )


def _rows(tile, banks, indices=None, *, grouped=False):
    bank, (index, factor, start) = banks[tile.name]
    columns = math.gcd(bank.shape[-1], *(stride // tile.dtype.num_bits for stride in tile.bit_strides[:-1]))
    # Down-projection IC waves may split one original physical matrix row.
    # Keep every static/runtime coordinate in that smaller contiguous row unit.
    ratio = bank.shape[-1] // columns
    factor *= ratio
    start *= ratio
    if indices is not None and len(tile.shape) == 1:
        # Expert scalar scales index elements instead of matrix rows.
        factor *= columns
        start *= columns
        columns = 1
        tile = tile.reshape(tile.shape[0], 1)
    if tile.shape[-1] > columns:
        assert tile.shape[-1] % columns == 0
        tile = tile.reshape(*tile.shape[:-1], tile.shape[-1] // columns, columns)
    width = tile.shape[-1]
    bits = tile.dtype.num_bits
    element_offset = (tile.offset - bank.offset) * 8 // bits
    row_offset, column = divmod(element_offset, columns)
    assert column + width <= columns
    shape = tile.shape[:-1]
    offsets_shape = (1, *shape[1:]) if indices is not None else shape
    offsets = np.full(offsets_shape or (1,), start + row_offset, dtype=np.uint32)
    for axis, size in enumerate(offsets_shape):
        assert tile.bit_strides[axis] % (columns * bits) == 0
        stride = tile.bit_strides[axis] // (columns * bits)
        offsets += (
            np.arange(size, dtype=np.uint32).reshape((1,) * axis + (size,) + (1,) * (len(shape) - axis - 1)) * stride
        )
    group = 1
    flat = offsets.reshape(-1)
    expert_stride = None if indices is None else tile.bit_strides[0] // (columns * bits)
    # A complete contiguous payload can use fewer, larger gather rows. Writes
    # stay two-dimensional so partial state/KV updates preserve their aliases.
    if grouped and width == columns and flat.size > 1 and np.all(np.diff(flat) == 1):
        divisor = math.gcd(
            factor,
            int(flat[0]),
            flat.size,
            bank.shape_size // columns,
            0 if expert_stride is None else expert_stride,
        )
        # Keep grouped row coordinates within the backend's UINT16 expansion.
        group = min(divisor & -divisor, 32768)
        factor //= group
        offsets = flat[::group] // group
        if expert_stride is not None:
            expert_stride //= group
    # A pointer's one-page header cannot bound its full backing row addresses.
    # Keep those coordinates integer, including odd token rows beyond 2**24.
    exact_float = not banks.get(("pointer", bank.name), False) and bank.shape_size // columns // group <= 2**24
    selected = (
        None
        if indices is None
        else (indices.name, indices.dtype.typename, indices.shape, indices.offset, indices.bit_strides)
    )
    key = (
        "row_ids",
        (index.name, index.dtype.typename, index.shape, index.offset, index.bit_strides),
        factor,
        tuple(offsets.reshape(-1)),
        selected,
        expert_stride,
    )
    if key not in banks:
        if indices is not None:
            assert shape
            local = _linear(
                indices.reshape(-1, *([1] * (len(shape) - 1))),
                expert_stride,
                offsets,
                exact_float=exact_float,
            )
        else:
            local = offsets.reshape(-1)
        banks[key] = _linear(index, factor, local, exact_float=exact_float).reshape(-1)
    source = bank.reshape(-1, group * columns) if group > 1 else bank.reshape(-1, columns)[:, column : column + width]
    return source, banks[key]


def load_tile(x, *, banks=None, r=None, index=None, kv_page=False):
    """Load a static tile, optionally selecting its leading axis at runtime.

    A supplied scalar ``index`` removes the leading axis from the result.
    Runtime bank layers and that axis share one flattened index;
    the remaining dimensions retain their static slices and physical strides.
    Set ``kv_page`` to allow DescriptorLoad for a KV page.
    """
    shape = x.shape if index is None else x.shape[1:] or (1,)
    layer_base = banks.get(("kv_layer_base", x.name)) if kv_page and index is not None and banks else None
    if not banks or x.name not in banks or layer_base is not None:
        if index is None:
            if x.memory_type != ax.MemoryType.DDR:
                return x if r is None else ax.dsl.move(x, r=r)
            return ax.dsl.load(x, r=r)
        source = x
    else:
        bank, (layer, stride, start) = banks[x.name]
        bits = x.dtype.num_bits
        layer_elements = stride * bank.shape[-1]
        offset = (x.offset - bank.offset) * 8 // bits + start * bank.shape[-1]
        if index is None:
            index = layer
            span = layer_elements
            tile = x
        else:
            span = x.bit_strides[0] // bits
            assert layer_elements % span == 0
            index = _linear(
                layer,
                layer_elements // span,
                index,
                exact_float=bank.shape_size // span <= 2**24,
            )
            tile = x[:1].reshape(*shape)
        base, offset = divmod(offset, span)
        if base:
            index = _linear(
                index,
                1,
                np.array([base], dtype=np.uint32),
                exact_float=bank.shape_size // span <= 2**24,
            )

        # Recover the full physical axes before applying the static tile slices.
        # This preserves cropped channels without flattening them into row IDs.
        physical_shape = [bank.shape_size // span]
        slices = [slice(None)]
        for size, bit_stride in zip(tile.shape, tile.bit_strides):
            if size == 1:
                continue
            element_stride = bit_stride // bits
            assert span % element_stride == 0
            physical_shape.append(span // element_stride)
            first, offset = divmod(offset, element_stride)
            slices.append(slice(first, first + size))
            span = element_stride
        if span > 1:
            physical_shape.append(span)
            slices.append(slice(offset, offset + 1))
        source = bank.reshape(*physical_shape)[tuple(slices)]
    # Match the source view used by index_select before the Gather rewrite.
    # KV and pointer-backed views need the original physical page stride.
    if not kv_page and not (banks and banks.get(("pointer", source.name), False)):
        source = source.reshape(source.shape[0], *shape)
    target = None if r is None else r.reshape(1, *source.shape[1:])
    result = _select(source, index, dim=0, r=target, banks=banks, kv_page=kv_page, start_addr=layer_base)
    return result.reshape(*shape) if r is None else r


def load_shared_scale_rows(scale, *, banks=None):
    """Read each complete scale row once, shared by all IC-sharded consumers."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert scale.ndim == 2 and scale.shape[0] % cores == 0
    rows = scale.shape[0] // cores
    owned = slice(core * rows, (core + 1) * rows)
    result = ax.dsl.create_tensor(scale.shape, scale.dtype, ax.MemoryType.SHARED_OCM)
    load_tile(scale[owned, :], r=result[owned, :], banks=banks)
    axd.pub(result)
    axd.sub(result)
    return result


def store_tile(x, *, r, banks=None):
    if not banks or r.name not in banks:
        return ax.dsl.store(x, r=r)
    target, rows = _rows(r, banks)
    ax.dsl.select_scatter(x.reshape(-1, target.shape[-1]), rows, dim=0, r=target)


def gather_rows(x, indices, *, dim, r=None, banks=None):
    if not banks or x.name not in banks:
        return _select(x, indices, dim=dim, r=r, banks=banks)
    assert dim == 0
    if indices.memory_type == ax.MemoryType.DDR:
        indices = ax.dsl.load(indices)
    source, rows = _rows(x, banks, indices, grouped=r is None or r.is_contiguous())
    result = _select(source, rows, dim=0, r=None if r is None else r.reshape(-1, *source.shape[1:]), banks=banks)
    return result.reshape(*indices.shape, *x.shape[1:]) if r is None else r


def scatter_rows(x, indices, *, dim, r, banks=None):
    if not banks or r.name not in banks:
        return ax.dsl.select_scatter(x, indices, dim=dim, r=r)
    assert dim == 0
    if indices.memory_type == ax.MemoryType.DDR:
        indices = ax.dsl.load(indices)
    target, rows = _rows(r, banks, indices)
    ax.dsl.select_scatter(x.reshape(-1, target.shape[-1]), rows, dim=0, r=target)
    return r
