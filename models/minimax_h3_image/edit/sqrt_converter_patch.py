"""Local overlay: add the upstream `aten::sqrt -> AxSqrt` converter.

The current `npu-up` checkout (6f539383b0) predates the converter that lives
on `origin/feat/h3_board_fl2va`; registering it here keeps the shared tree
untouched.  `sqrt` is needed by the decomposed GroupNorm in the VAE encoder.
"""
from __future__ import annotations

import torch.fx

from axera_air.fx_convert.node_handlers import output_dtype_for, resolve_args
from axera_air.ops.registry import Aten2AxResult, aten_op_shared
from axnn.frontend.graph_utils import OpInfo


@aten_op_shared("aten::sqrt")
def convert_sqrt(node: torch.fx.Node, state: dict) -> Aten2AxResult:
    args = resolve_args(node, state, ["self"])
    return Aten2AxResult(
        [
            OpInfo(
                op_name=node.name,
                op_type="AxSqrt",
                inputs={"x": args["self"]},
                outputs={"r": state["name_to_tensor"][node.name]},
                attrs={"output_dtype": output_dtype_for(node, state)},
            )
        ]
    )
