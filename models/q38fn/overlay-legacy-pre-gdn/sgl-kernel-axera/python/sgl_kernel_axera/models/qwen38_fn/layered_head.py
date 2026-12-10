"""Final HC read and LM head for host-scheduled 256-row prefill."""

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import lm_head_value
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read_streaming
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4

WEIGHT_NAMES = (
    "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
    *dense_nvfp4.names("hc", dense_nvfp4.HEAD_SCALE_NAMES[:4]),
    *dense_nvfp4.names("lm_head", dense_nvfp4.HEAD_SCALE_NAMES[4:]),
)


def head_value(res_in, mixed, logits, **weights):
    """Read the final residual into an IO scratch and write FP32 logits."""
    rows = res_in.shape[0]
    assert rows == 256
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    hc_read_streaming(
        res_in, final[0], final[1], final[2], None,
        banks=banks, out_mixed=mixed,
        w_down_scale=weights.get("final_hc_down_scale"),
        w_down_scale2=weights.get("final_hc_down_scale2"),
        w_up_scale=weights.get("final_hc_up_scale"),
        w_up_scale2=weights.get("final_hc_up_scale2"),
    )
    lm_head_value(
        mixed, weights["lm_head"], logits,
        weight_scale=weights.get("lm_head_scale"),
        weight_scale2=weights.get("lm_head_scale2"),
    )
    return logits


head_kernel = create_kernel(
    head_value, set(WEIGHT_NAMES), run_mode=RUN_MODE,
)


__all__ = ["WEIGHT_NAMES", "head_kernel", "head_value"]
