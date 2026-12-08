import typing

from axnn.dsl import util
from axnn.dsl.ctx import ctx
from axnn.dsl.ctx import SubContext
from axnn.dsl.util import DslTensor as Tensor
from axnn.yasched.onepass_graph import Graph
from axnn.yasched.onepass_op import BaseOp


def graph_create(outer_ctx_chip, outer_ctx_core, body_func: callable, *operands) -> Graph:
    inner_ctx_chip = SubContext()
    inner_ctx_core = SubContext()
    inner_ctx_chip.args = operands
    inner_ctx_chip.grid_index = outer_ctx_chip.grid_index
    inner_ctx_chip.grid_shape = outer_ctx_chip.grid_shape
    inner_ctx_chip.op_counter = outer_ctx_chip.op_counter
    inner_ctx_chip.tensor_name_counter = outer_ctx_chip.tensor_name_counter
    inner_ctx_chip.tensors = outer_ctx_chip.tensors
    inner_ctx_chip.derived_tensor_ops = outer_ctx_chip.derived_tensor_ops
    inner_ctx_chip.constants = outer_ctx_chip.constants
    inner_ctx_chip.ddr_tensor = outer_ctx_chip.ddr_tensor
    inner_ctx_chip.shared_ocm_tensors = outer_ctx_chip.shared_ocm_tensors
    inner_ctx_chip.shared_ocm_tensor_idx = outer_ctx_chip.shared_ocm_tensor_idx
    inner_ctx_core.op_counter = outer_ctx_core.op_counter
    inner_ctx_core.tensor_name_counter = outer_ctx_core.tensor_name_counter
    inner_ctx_core.tensors = outer_ctx_core.tensors
    inner_ctx_core.derived_tensor_ops = outer_ctx_core.derived_tensor_ops
    inner_ctx_core.tensor_pub_versions = outer_ctx_core.tensor_pub_versions

    ctx.push_sub_ctx(inner_ctx_chip, inner_ctx_core)
    try:
        inner_ctx_chip.input_names = [util.get_name(t) for t in operands if isinstance(t, Tensor)]
        results = body_func(*operands)
        inner_ctx_chip.output_names = [util.get_name(t) for t in results if isinstance(t, Tensor)]
        return Graph(
            ops=inner_ctx_chip.ops + inner_ctx_core.ops,
            tensors=inner_ctx_chip.tensors | inner_ctx_core.tensors,
            inputs=inner_ctx_chip.input_names,
            outputs=inner_ctx_chip.output_names,
            constants=inner_ctx_chip.constants,
            ddr_tensor=inner_ctx_chip.ddr_tensor,
            rtv_tensor=inner_ctx_chip.input_names + inner_ctx_chip.output_names,
            name=body_func.__name__,
        )
    finally:
        outer_ctx_chip.shared_ocm_tensor_idx = inner_ctx_chip.shared_ocm_tensor_idx
        ctx.pop_sub_ctx()


def switch(
    selector: Tensor,
    branches: typing.Dict[int, typing.Callable],
    *operands,
) -> typing.List[Tensor]:
    """Record a switch with dense numeric cases.

    This is an AXDSL-only control-flow API. Every branch is traced immediately
    into a child Graph, while runtime execution selects exactly one branch.
    Keys must be the dense range ``0..N-1`` because the backend uses
    ``selector`` as a branch-table index. A default branch is not supported.

    Args:
        selector: Scalar tensor containing the runtime branch-table index. Its
            value must be in ``0..len(branches)-1``.
        branches: Mapping from dense integer case values to branch callables.
            Every callable receives ``operands`` and must return the same
            ordered tensor list.
        *operands: Tensors passed to every branch callable while tracing.

    Returns:
        The common ordered list of branch output tensors.

    Raises:
        AssertionError: If branch keys, callables, or outputs violate the
            switch contract.
    """
    assert isinstance(branches, dict), "switch branches must be a dict"
    assert all(isinstance(key, int) and not isinstance(key, bool) for key in branches), "switch keys must be integers"
    case_values = sorted(branches)
    assert case_values, "switch requires at least one numeric case"
    assert case_values == list(range(len(case_values))), "switch integer keys must be dense from 0"
    assert all(callable(branch) for branch in branches.values()), "switch branch values must be callable"

    outer_ctx_chip = ctx.sub_ctxs[ctx.chip_id][-1]
    outer_ctx_core = ctx.sub_ctxs[ctx.chip_id][ctx.core_id]

    # 每个 case 函数都会在临时 context 中执行一次，将其中的 DSL op 录制成独立 Graph。
    branch_bodies = {}
    for case_value in case_values:
        branch_graph = graph_create(outer_ctx_chip, outer_ctx_core, branches[case_value], *operands)
        branch_bodies[case_value] = branch_graph

    # Switch 的结果是 op 的正式输出契约，不应再额外存一份 result_names attr。
    # 每个 branch 必须返回相同且顺序一致的 tensor，外层才能用同一组结果描述所有分支。
    outputs_list = list(branch_bodies[case_values[0]].outputs)
    assert all(
        list(body.outputs) == outputs_list for body in branch_bodies.values()
    ), "switch branches must have identical ordered outputs"

    # AxSwitch 自身只消费 selector；branch operands 由各 branch Graph 内的普通 op 引用。
    inputs_spec = {"selector": util.get_name(selector)}

    # 与 ONNX 的 GRAPH/GRAPHS attribute 一样，branch Graph 是 AxSwitch attrs
    # 中的结构化属性。图遍历和可视化会递归展开这些子图。
    idx_op = outer_ctx_core.op_counter["AxSwitch"]
    op = BaseOp(
        name=f"switch_{idx_op}",
        type="AxSwitch",
        attrs={"branches": branch_bodies},
        inputs_spec=inputs_spec,
        outputs_spec={f"results.{i}": name for i, name in enumerate(outputs_list)},
        show=outer_ctx_core.show,
    )

    outer_ctx_core.ops.append(op)
    outer_ctx_core.op_counter["AxSwitch"] += 1

    tensors = outer_ctx_core.tensors | outer_ctx_chip.tensors
    return [tensors[name] for name in outputs_list]
