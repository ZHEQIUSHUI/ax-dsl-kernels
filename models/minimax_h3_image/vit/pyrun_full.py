"""Full-pipeline PyRun (NumPy/torch) replay of the runtime-grid ViT.

Same DSL graph as the compiled axmodels, executed with ``RunMode.PYRUN`` so
the 27-layer loop is fast enough to check every golden case.  CRUN results are
the release evidence; this is the cheap same-math cross-check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels"))
sys.path.insert(0, str(ROOT / "deliver"))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")

import numpy as np
import torch

import host_ref as R
import run_vit_crun as RC

torch.set_num_threads(int(os.environ.get("PYRUN_THREADS", "8")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--layers", type=int, default=27)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-dir", default="")
    args = ap.parse_args()

    px, grids, merger_ref, deep_ref, layer_ref = RC.load_golden(args.case)
    allw = RC.load_weights()
    bf = torch.bfloat16

    gh, gw = int(grids[0, 1]), int(grids[0, 2])
    used = gh * gw
    cap = args.cap or R.runtime_cap(used)
    rows = px[:used]

    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    os.environ["VIT_CAP"] = str(cap)
    import vit_kernels as K
    assert K.CAP == cap, f"vit_kernels imported with CAP={K.CAP}, need {cap}"

    build = {}
    for name, builder in K.KERNELS.items():
        py = ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False,
                        dump_path=f"/tmp/h3vit_pyrun_{cap}/{name}")
        build[name] = py(builder.func)

    wall = {}

    def call(name, *values):
        t0 = time.time()
        out = build[name][K.CORES](*values)
        wall[name] = wall.get(name, 0.0) + time.time() - t0
        return tuple(out) if isinstance(out, (tuple, list)) else (out,)

    w_patch = allw["model.visual.patch_embed.proj.weight"].sum(2).reshape(R.HIDDEN, R.IN_CHANNELS * R.PATCH * R.PATCH).contiguous()
    b_patch = allw["model.visual.patch_embed.proj.bias"]
    pos_weight = allw["model.visual.pos_embed.weight"].float().numpy()

    bounds = torch.from_numpy(R.sequence_bounds(used, cap))
    px_frames = torch.from_numpy(R.patch_frames(rows.float().numpy())).to(bf)
    pos = torch.from_numpy(R.bilinear_pos_embed(pos_weight, gh, gw)).to(bf)
    cos, sin = R.vision_rotary(gh, gw)
    cos, sin = R.pad_sincos(cos, sin, used)
    px_pad = RC.pad(px_frames, used, cap)
    pos_pad = RC.pad(pos, used, cap)
    cos_pad = RC.pad(torch.from_numpy(cos), used, cap, bf)
    sin_pad = RC.pad(torch.from_numpy(sin), used, cap, bf)
    print(f"case={args.case} grid=({gh},{gw}) used={used} cap={cap} layers={args.layers}", flush=True)

    result = {"case": args.case, "gh": gh, "gw": gw, "used": used, "cap": cap,
              "layers": args.layers}

    z = lambda *shape: torch.zeros(shape, dtype=bf)
    x = z(cap, R.HIDDEN)
    call("embed", bounds, px_pad, w_patch, b_patch, pos_pad, x)
    if "x0" in layer_ref:
        result["x0"] = RC.stats(x[:used], layer_ref["x0"][:used])
        print("  x0", json.dumps(result["x0"]), flush=True)

    deeps = [[], [], []]
    layers = {}
    for layer in range(27):
        if layer >= args.layers:
            break
        p = f"model.visual.blocks.{layer}."
        q, k, v = z(K.CORES, cap, K.HC), z(K.CORES, cap, K.HC), z(K.CORES, cap, K.HC)
        call("pre", bounds, x, cos_pad, sin_pad,
             allw[p + "norm1.weight"], allw[p + "norm1.bias"],
             allw[p + "attn.qkv.weight"], allw[p + "attn.qkv.bias"], q, k, v)
        a = z(K.CORES, cap, K.HC)
        call("attn", bounds, q, k, v, a)
        y = z(cap, R.HIDDEN)
        call("post", bounds, x, a,
             allw[p + "attn.proj.weight"], allw[p + "attn.proj.bias"],
             allw[p + "norm2.weight"], allw[p + "norm2.bias"],
             allw[p + "mlp.linear_fc1.weight"], allw[p + "mlp.linear_fc1.bias"],
             allw[p + "mlp.linear_fc2.weight"], allw[p + "mlp.linear_fc2.bias"], y)
        x = y.clone()
        if f"layer{layer}" in layer_ref:
            layers[f"layer{layer}"] = RC.stats(x[:used], layer_ref[f"layer{layer}"][:used])
            print(f"  layer{layer}", json.dumps(layers[f"layer{layer}"]), flush=True)
        if layer in R.DEEPSTACK_LAYERS:
            j = R.DEEPSTACK_LAYERS.index(layer)
            d = f"model.visual.deepstack_merger_list.{j}."
            out = z(cap // K.G, R.OUT_HIDDEN)
            call("merge_ds", bounds, x,
                 allw[d + "norm.weight"], allw[d + "norm.bias"],
                 allw[d + "linear_fc1.weight"], allw[d + "linear_fc1.bias"],
                 allw[d + "linear_fc2.weight"], allw[d + "linear_fc2.bias"], out)
            deeps[j].append(out[: used // 4].float().clone())
    result["layers_checked"] = layers

    if args.layers >= 27:
        out = z(cap // K.G, R.OUT_HIDDEN)
        call("merge", bounds, x,
             allw["model.visual.merger.norm.weight"], allw["model.visual.merger.norm.bias"],
             allw["model.visual.merger.linear_fc1.weight"], allw["model.visual.merger.linear_fc1.bias"],
             allw["model.visual.merger.linear_fc2.weight"], allw["model.visual.merger.linear_fc2.bias"], out)
        m = out[: used // 4]
        result["merger"] = RC.stats(m, merger_ref)
        print("  merger", json.dumps(result["merger"]), flush=True)
        for j in range(3):
            result[f"deepstack_{j}"] = RC.stats(deeps[j][0], deep_ref[j])
            print(f"  deepstack_{j}", json.dumps(result[f"deepstack_{j}"]), flush=True)
        if args.save_dir:
            sd = Path(args.save_dir); sd.mkdir(parents=True, exist_ok=True)
            torch.save(m.float(), sd / "merger.pt")
            for j in range(3):
                torch.save(deeps[j][0].float(), sd / f"deepstack_{j}.pt")

    result["wall_s"] = {k: round(v, 2) for k, v in wall.items()}
    out_path = Path(args.out) if args.out else ROOT / "logs" / f"pyrun_{args.tag or args.case}.json"
    out_path.write_text(json.dumps(result, indent=1))
    print(json.dumps({"wall_s": result["wall_s"], "result": str(out_path)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
