"""Print the inputs of a BRUN cache key so host and board runs can be diffed."""

from __future__ import annotations

import json


def describe(builder) -> dict:
    from axnn.dsl.cache import resolve_external_vars
    from axnn.dsl.ctx import ctx as dsl_ctx

    chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
    io_names = set(chip_ctx.input_names + chip_ctx.output_names)
    arg_names = [arg.arg for arg in chip_ctx.ast.body[0].args.args]
    const_names = [name for name in arg_names if name not in io_names]

    def plain(value):
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        return repr(value)

    return {
        "kernel": builder.func.__name__,
        "io_shapes": [list(chip_ctx.inputs[name].shape) for name in chip_ctx.input_names]
        + [list(chip_ctx.outputs[name].shape) for name in chip_ctx.output_names],
        "io_dtypes": [str(chip_ctx.inputs[name].dtype) for name in chip_ctx.input_names]
        + [str(chip_ctx.outputs[name].dtype) for name in chip_ctx.output_names],
        "const_names": const_names,
        "const_values": [plain(chip_ctx.args[name]) for name in const_names],
        "grid_shape": list(chip_ctx.grid_shape),
        "external_vars": plain(resolve_external_vars(builder.cache_external_var_refs)),
        "dependency_versions": plain(builder.cache_dependency_versions),
        "toolchain": [builder.cache_toolchain_version, builder.cache_toolchain_commit],
        "prefetch": builder._enable_cross_block_idma_prefetch,
    }


def dump(builder) -> None:
    print("KEYCOMP", json.dumps(describe(builder), sort_keys=True), flush=True)
