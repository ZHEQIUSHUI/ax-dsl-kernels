"""Same E1 inputs at two capacity tiers: padded rows must not change valid rows.

The script runs one process per tier because ``vit_kernels.CAP`` is fixed at
import time:

  python kernels/check_padding.py --cap 5120  --out /tmp/pad5120.pt
  python kernels/check_padding.py --cap 12800 --out /tmp/pad12800.pt
  python kernels/check_padding.py --compare /tmp/pad5120.pt /tmp/pad12800.pt

It exercises every kernel family: embed from the real E1 pixels, one full
layer (golden layer-0 input), the main merger from golden layer 26, and the
deepstack mergers from golden layers 8 and 24.  PYRUN is used because the
arithmetic graph is identical to CRUN; the CRUN tier comparison is separate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels"))
sys.path.insert(0, str(ROOT / "deliver"))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")

import host_ref as R
import run_vit_crun as RC

torch.set_num_threads(int(os.environ.get("PYRUN_THREADS", "4")))


def build(cap: int):
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    os.environ["VIT_CAP"] = str(cap)
    import vit_kernels as K
    assert K.CAP == cap
    out = {}
    for name, builder in K.KERNELS.items():
        py = ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False,
                        dump_path=f"/tmp/h3vit_pad_{cap}/{name}")
        out[name] = py(builder.func)
    return K, out


def run(cap: int, dest: Path) -> None:
    K, b = build(cap)
    bf = torch.bfloat16
    px, grids, _, _, ref = RC.load_golden("e1_one_ref")
    w = RC.load_weights()
    gh, gw = int(grids[0, 1]), int(grids[0, 2])
    used = gh * gw
    bounds = torch.from_numpy(R.sequence_bounds(used, cap))
    z = lambda *shape: torch.zeros(shape, dtype=bf)

    def call(name, *values):
        return b[name][K.CORES](*values)

    # embed from real pixels
    pos = torch.from_numpy(R.bilinear_pos_embed(w["model.visual.pos_embed.weight"].float().numpy(), gh, gw)).to(bf)
    px_pad = RC.pad(torch.from_numpy(R.patch_frames(px[:used].float().numpy())).to(bf), used, cap)
    pos_pad = RC.pad(pos, used, cap)
    wp = w["model.visual.patch_embed.proj.weight"].sum(2).reshape(R.HIDDEN, 3 * 256).contiguous()
    x = z(cap, R.HIDDEN)
    call("embed", bounds, px_pad, wp, w["model.visual.patch_embed.proj.bias"], pos_pad, x)
    x0_embed = x[:used].float().clone()

    # one full layer from the official embedding output (same input both tiers)
    x = RC.pad(ref["x0"], used, cap)
    cos, sin = R.pad_sincos(*R.vision_rotary(gh, gw), used)
    cos = RC.pad(torch.from_numpy(cos), used, cap, bf)
    sin = RC.pad(torch.from_numpy(sin), used, cap, bf)
    p = "model.visual.blocks.0."
    q, k, v = z(K.CORES, cap, K.HC), z(K.CORES, cap, K.HC), z(K.CORES, cap, K.HC)
    call("pre", bounds, x, cos, sin, w[p + "norm1.weight"], w[p + "norm1.bias"],
         w[p + "attn.qkv.weight"], w[p + "attn.qkv.bias"], q, k, v)
    a = z(K.CORES, cap, K.HC)
    call("attn", bounds, q, k, v, a)
    y = z(cap, R.HIDDEN)
    call("post", bounds, x, a, w[p + "attn.proj.weight"], w[p + "attn.proj.bias"],
         w[p + "norm2.weight"], w[p + "norm2.bias"], w[p + "mlp.linear_fc1.weight"],
         w[p + "mlp.linear_fc1.bias"], w[p + "mlp.linear_fc2.weight"],
         w[p + "mlp.linear_fc2.bias"], y)
    layer0 = y[:used].float().clone()

    def merger(prefix: str, hidden: torch.Tensor, rows: int):
        hin = RC.pad(hidden, used, cap)
        out = z(cap // K.G, R.OUT_HIDDEN)
        call(rows, bounds, hin, w[prefix + "norm.weight"], w[prefix + "norm.bias"],
             w[prefix + "linear_fc1.weight"], w[prefix + "linear_fc1.bias"],
             w[prefix + "linear_fc2.weight"], w[prefix + "linear_fc2.bias"], out)
        return out[: used // 4].float().clone()

    main = merger("model.visual.merger.", ref["layer26"], "merge")
    deep8 = merger("model.visual.deepstack_merger_list.0.", ref["layer8"], "merge_ds")
    deep24 = merger("model.visual.deepstack_merger_list.2.", ref["layer24"], "merge_ds")
    torch.save({"cap": cap, "used": used, "x0": x0_embed, "layer0": layer0,
                "merger": main, "deep8": deep8, "deep24": deep24}, dest)
    print(f"wrote {dest} cap={cap}", flush=True)


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return {"cos": float((a * b).sum() / (a.square().sum().sqrt() * b.square().sum().sqrt())),
            "max_abs": float((a - b).abs().max()),
            "exact": bool(torch.equal(a, b))}


def compare(p1: Path, p2: Path) -> None:
    a, b = torch.load(p1, weights_only=True), torch.load(p2, weights_only=True)
    out = {"cap_a": a["cap"], "cap_b": b["cap"], "used": a["used"]}
    for key in ("x0", "layer0", "merger", "deep8", "deep24"):
        out[key] = stats(a[key], b[key])
        print(key, json.dumps(out[key]), flush=True)
    dest = ROOT / "logs" / f"padding_{a['cap']}_vs_{b['cap']}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("WROTE", dest, flush=True)


def compare_crun_out(p1: Path, p2: Path) -> None:
    a, b = torch.load(p1, weights_only=True), torch.load(p2, weights_only=True)
    if a["used"] != b["used"]:
        raise SystemExit(f"different used: {a['used']} vs {b['used']}")
    out = {"cap_a": a["cap"], "cap_b": b["cap"], "used": a["used"], "label": a["label"],
           "valid_output_rows": a["used"] // 4}
    out["out"] = stats(a["out"], b["out"])
    print("out", json.dumps(out["out"]), flush=True)
    dest = ROOT / "logs" / f"padding_crun_{a['cap']}_vs_{b['cap']}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("WROTE", dest, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path)
    ap.add_argument("--compare-crun-out", nargs=2, type=Path,
                    help="two run_merge_golden.py --out-pt files from different CAP tiers")
    args = ap.parse_args()
    if args.compare_crun_out:
        compare_crun_out(*args.compare_crun_out)
    elif args.compare:
        compare(*args.compare)
    else:
        if not args.cap or not args.out:
            raise SystemExit("need --cap and --out")
        run(args.cap, args.out)


if __name__ == "__main__":
    main()
