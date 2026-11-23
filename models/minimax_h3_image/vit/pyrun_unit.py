"""Fast PyRun (numpy) unit test of the six kernels at CAP=512, used=512."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("VIT_CAP", "512")
os.environ.setdefault("VIT_DUMP", "/tmp/h3vit_pyrun")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "deliver"))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")

import numpy as np
import torch
from safetensors import safe_open

import axnn.dsl as ax
import axnn.opset.oprdef as _opr
_orig_pyrun = _opr.OprImpl.pyrun
def _dbg_pyrun(self, inputs):
    if self._name == "AxDynamicLd":
        arr = __import__("numpy").asarray
        try:
            return _orig_pyrun(self, inputs)
        except AssertionError:
            print("LD FAIL x", getattr(inputs["x"], "shape", None), "attrs", self._attrs,
                  "off", arr(inputs["src_offset"]).reshape(-1), "shape", arr(inputs["shape"]).reshape(-1), flush=True)
            raise
    return _orig_pyrun(self, inputs)
_opr.OprImpl.pyrun = _dbg_pyrun
import host_ref as R
import vit_kernels as K

WEIGHTS = "/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors"
USED = 512


def stats(a, b):
    a = torch.as_tensor(a).double().reshape(-1)
    b = torch.as_tensor(b).double().reshape(-1)
    return {"cos": float((a * b).sum() / (a.square().sum().sqrt() * b.square().sum().sqrt())),
            "rel_l2": float((a - b).norm() / b.norm()),
            "max_abs": float((a - b).abs().max())}


def main():
    ax.init(chip_num=1, core_num=4)
    build = {}
    for name, builder in K.KERNELS.items():
        py = ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False, dump_path=f"/tmp/h3vit_pyrun/{name}")
        build[name] = py(builder.func)

    with safe_open(WEIGHTS, framework="pt", device="cpu") as f:
        allw = {n: f.get_tensor(n) for n in f.keys()}
    get = lambda n: allw[n]
    w_patch = get("model.visual.patch_embed.proj.weight").sum(2).reshape(K.H, K.CP).contiguous()
    b_patch = get("model.visual.patch_embed.proj.bias")
    pos_weight = get("model.visual.pos_embed.weight").float().numpy()

    cap = K.CAP
    bf = torch.bfloat16
    rng = np.random.default_rng(0)
    gh, gw = 16, 32  # 512 patch rows
    used = gh * gw
    assert used == USED
    px = torch.from_numpy(rng.standard_normal((used, K.CP)).astype(np.float32)).to(bf)
    pos = torch.from_numpy(R.bilinear_pos_embed(pos_weight, gh, gw)).to(bf)
    cos, sin = R.vision_rotary(gh, gw)
    cos, sin = R.pad_sincos(cos, sin, used)
    cos = torch.from_numpy(cos).to(bf)
    sin = torch.from_numpy(sin).to(bf)

    def pad(t, rows, dtype=None):
        out = torch.zeros((cap,) + tuple(t.shape[1:]), dtype=t.dtype if dtype is None else dtype)
        out[:rows] = t
        return out

    bounds = torch.from_numpy(R.sequence_bounds(used, cap))
    px_p = pad(px, used)
    pos_p = pad(pos, used)
    cos_p = pad(cos, used)
    sin_p = pad(sin, used)
    x = torch.zeros((cap, K.H), dtype=bf)
    build["embed"][K.CORES](bounds, px_p, w_patch, b_patch, pos_p, x)
    # numpy embed reference
    ref_x = (px_p[:used].float() @ w_patch.float().T + b_patch.float() + pos_p[:used].float())
    print("embed", stats(x[:used], ref_x))

    layer = 0
    p = f"model.visual.blocks.{layer}."
    w_qkv, b_qkv = get(p + "attn.qkv.weight"), get(p + "attn.qkv.bias")
    w_o, b_o = get(p + "attn.proj.weight"), get(p + "attn.proj.bias")
    ln1_w, ln1_b = get(p + "norm1.weight"), get(p + "norm1.bias")
    ln2_w, ln2_b = get(p + "norm2.weight"), get(p + "norm2.bias")
    w_up, b_up = get(p + "mlp.linear_fc1.weight"), get(p + "mlp.linear_fc1.bias")
    w_down, b_down = get(p + "mlp.linear_fc2.weight"), get(p + "mlp.linear_fc2.bias")
    q_out = torch.zeros((K.CORES, cap, K.HC), dtype=bf)
    k_out = torch.zeros_like(q_out)
    v_out = torch.zeros_like(q_out)
    attn = torch.zeros_like(q_out)
    y = torch.zeros((cap, K.H), dtype=bf)
    build["pre"][K.CORES](bounds, x, cos_p, sin_p, ln1_w, ln1_b, w_qkv, b_qkv, q_out, k_out, v_out)
    build["attn"][K.CORES](bounds, q_out, k_out, v_out, attn)
    build["post"][K.CORES](bounds, x, attn, w_o, b_o, ln2_w, ln2_b, w_up, b_up, w_down, b_down, y)
    npref = {n: allw[n].float().numpy() for n in R.weight_tensor_names()}
    ref_y = R.np_layer_reference(x[:used].float().numpy(), cos[:used, :36].float().numpy(), sin[:used, :36].float().numpy(), layer,
                                 lambda n: npref[n])
    print("layer0", stats(y[:used], ref_y))
    # kernel hidden after attention residual (x1) is not exposed, check y only.
    mw = {k: get(f"model.visual.merger.{k}") for k in ("norm.weight", "norm.bias",
          "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias")}
    out = torch.zeros((cap // K.G, K.OUT), dtype=torch.float32)
    build["merge"][K.CORES](bounds, y, mw["norm.weight"], mw["norm.bias"], mw["linear_fc1.weight"],
                   mw["linear_fc1.bias"], mw["linear_fc2.weight"], mw["linear_fc2.bias"], out)
    yf = y[:used].float().numpy()
    mean = yf.mean(-1, keepdims=True)
    var = ((yf - mean) ** 2).mean(-1, keepdims=True)
    h = (yf - mean) / np.sqrt(var + 1e-6) * mw["norm.weight"].float().numpy() + mw["norm.bias"].float().numpy()
    h = h.reshape(-1, 4 * K.H)
    u = h @ mw["linear_fc1.weight"].float().numpy().T + mw["linear_fc1.bias"].float().numpy()
    u = 0.5 * u * (1 + np.tanh(0.7978845608028654 * (u + 0.044715 * u ** 3)))
    ref_m = u @ mw["linear_fc2.weight"].float().numpy().T + mw["linear_fc2.bias"].float().numpy()
    print("merge", stats(out[: used // 4], ref_m))


if __name__ == "__main__":
    main()
