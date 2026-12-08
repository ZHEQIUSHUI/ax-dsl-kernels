"""CRUN replay of the runtime-grid ViT with real golden inputs.

This is the *real* AX8860 CRUN path: the DSL builders are called directly, so
each call compiles the whole kernel into one assembled model and simulates it
once with ``simulate_dynamic_assembled``.  ``builder.simulator_cycles`` is the
modelled device time in ns; ``build_context.json`` also carries the compile
schedule's ``estimated_cycles``.

Host loop: embed -> (pre, attn, post) x 27 -> deepstack mergers at 8/16/24 ->
main merger.  Weights are runtime tensors read from the released BF16 visual
tower safetensors; pos_embed / rotary tables come from ``deliver/host_ref.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deliver"))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")

import numpy as np
import torch
from safetensors import safe_open

import host_ref as R

WEIGHTS = Path("/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors")
NEW_GOLD = ROOT / "golden_new" / "out"
E1_GOLD = Path("/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref")
E2_GOLD = Path("/data/junda/work/qsmall/h3edit/golden/out/e2_two_refs")

CASES = {
    "e1_one_ref": E1_GOLD,
    "e2_two_refs": E2_GOLD,
    "n1_16x9": NEW_GOLD / "n1_16x9",
    "n2_9x16": NEW_GOLD / "n2_9x16",
    "n3_4x3": NEW_GOLD / "n3_4x3",
    "n4_21x9": NEW_GOLD / "n4_21x9",
}


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.double().reshape(-1)
    want = want.double().reshape(-1)
    return {
        "cos": float((got * want).sum() / (got.square().sum().sqrt() * want.square().sum().sqrt())),
        "rel_l2": float((got - want).norm() / want.norm()),
        "max_abs": float((got - want).abs().max()),
        "rms_got": float(got.square().mean().sqrt()),
        "rms_want": float(want.square().mean().sqrt()),
    }


def load_golden(case: str):
    d = CASES[case]
    px_file = d / ("vision_pixel_values.pt" if (d / "vision_pixel_values.pt").exists() else "pixel_values.pt")
    grid_file = d / ("vision_grid_thw.pt" if (d / "vision_grid_thw.pt").exists() else "image_grid_thw.pt")
    px = torch.load(px_file, weights_only=True)
    grid = torch.load(grid_file, weights_only=True)
    if isinstance(px, list):
        px = torch.cat([x.to(torch.bfloat16) for x in px], dim=0)
    if isinstance(grid, (list, tuple)):
        grid = torch.cat([torch.as_tensor(g).reshape(-1, 3) for g in grid], 0)
    else:
        grid = torch.as_tensor(grid).reshape(-1, 3)
    merger = torch.load(d / "vision_merger.pt", weights_only=True)
    deep = [torch.load(d / f"vision_deepstack_{i}.pt", weights_only=True) for i in range(3)]
    layers = {}
    ldir = d / "layers"
    if not ldir.exists():
        ldir = ROOT / "golden_new" / case / "layers"
    if ldir.exists():
        for p in ldir.glob("*.pt"):
            layers[p.stem] = torch.load(p, weights_only=True)
    return px, grid, merger, deep, layers


def load_weights():
    with safe_open(WEIGHTS, framework="pt", device="cpu") as f:
        return {n: f.get_tensor(n) for n in f.keys()}


def pad(t: torch.Tensor, rows: int, cap: int, dtype=None) -> torch.Tensor:
    out = torch.zeros((cap,) + tuple(t.shape[1:]), dtype=t.dtype if dtype is None else dtype)
    out[:rows] = t
    return out


def graph_summary(dump_path: Path):
    p = dump_path / "build_context.json"
    if not p.exists():
        return None
    ctx = json.loads(p.read_text())
    info = ctx.get("npu_graph_info") or {}
    return {
        "simulator_cycles": ctx.get("simulator_cycles"),
        "estimated_cycles": info.get("estimated_cycles"),
        "simulator_cycle_time_ns": info.get("simulator_cycle_time_ns"),
        "mcode_bytes": info.get("mcode_bytes"),
        "ddr_read_bytes": info.get("ddr_read_bytes"),
        "ddr_write_bytes": info.get("ddr_write_bytes"),
        "ocm_bytes": info.get("ocm_bytes"),
        "eu_cycles": info.get("eu_cycles"),
        "eu_duty_cycles": info.get("eu_duty_cycles"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--layers", type=int, default=27)
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--dump-root", default="")
    args = ap.parse_args()

    case = args.case
    px, grids, merger_ref, deep_ref, layer_ref = load_golden(case)
    allw = load_weights()
    bf = torch.bfloat16
    n_refs = grids.shape[0] if args.max_refs <= 0 else min(args.max_refs, grids.shape[0])
    refs = []
    cursor = 0
    for k in range(n_refs):
        gh, gw = int(grids[k, 1]), int(grids[k, 2])
        used = gh * gw
        rows = px[cursor : cursor + used]
        cursor += used
        cap = args.cap or R.runtime_cap(used)
        refs.append((gh, gw, used, cap, rows))
    caps = {r[3] for r in refs}
    if len(caps) != 1:
        raise SystemExit(f"mixed capacity tiers in one run: {caps}")
    cap = caps.pop()

    dump_root = Path(args.dump_root) if args.dump_root else ROOT / "build" / "crun" / (args.tag or f"{case}_cap{cap}")
    os.environ["VIT_CAP"] = str(cap)
    os.environ["VIT_DUMP"] = str(dump_root)
    dump_root.mkdir(parents=True, exist_ok=True)

    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    import vit_kernels as K

    builders = {}
    for name, b in K.KERNELS.items():
        b.cache_path = dump_root / "cache" / name
        b.dump_path = dump_root / name
        b.cache_path.mkdir(parents=True, exist_ok=True)
        b.dump_path.mkdir(parents=True, exist_ok=True)
        builders[name] = b
    print(f"case={case} cap={cap} refs={[(r[0], r[1], r[2]) for r in refs]} dump={dump_root}", flush=True)

    calls = []

    def call(name, *values):
        """Run one kernel; CRUN writes results in place into the output args."""
        b = builders[name]
        t0 = time.time()
        b[K.CORES](*values)
        wall = time.time() - t0
        ns = int(getattr(b, "simulator_cycles", 0) or 0)
        calls.append({"kernel": name, "sim_ns": ns, "wall_s": round(wall, 2)})

    w_patch = allw["model.visual.patch_embed.proj.weight"].sum(2).reshape(R.HIDDEN, R.IN_CHANNELS * R.PATCH * R.PATCH).contiguous()
    b_patch = allw["model.visual.patch_embed.proj.bias"]
    pos_weight = allw["model.visual.pos_embed.weight"].float().numpy()

    def zeros(*shape, dtype=bf):
        return torch.zeros(shape, dtype=dtype)

    mergers, deeps, layer_out = [], [[], [], []], {}
    for gi, (gh, gw, used, _cap, rows) in enumerate(refs):
        bounds = torch.from_numpy(R.sequence_bounds(used, cap))
        px_frames = torch.from_numpy(R.patch_frames(rows.float().numpy())).to(bf)
        pos = torch.from_numpy(R.bilinear_pos_embed(pos_weight, gh, gw)).to(bf)
        cos, sin = R.vision_rotary(gh, gw)
        cos, sin = R.pad_sincos(cos, sin, used)
        px_pad = pad(px_frames, used, cap)
        pos_pad = pad(pos, used, cap)
        cos_pad = pad(torch.from_numpy(cos), used, cap, bf)
        sin_pad = pad(torch.from_numpy(sin), used, cap, bf)

        x = zeros(cap, R.HIDDEN)
        call("embed", bounds, px_pad, w_patch, b_patch, pos_pad, x)
        if "x0" in layer_ref:
            print(f"  ref{gi} x0 {json.dumps(stats(x[:used], layer_ref['x0'][:used]))}", flush=True)

        for layer in range(27):
            if layer >= args.layers:
                break
            p = f"model.visual.blocks.{layer}."
            q = zeros(K.CORES, cap, K.HC)
            k = zeros(K.CORES, cap, K.HC)
            v = zeros(K.CORES, cap, K.HC)
            call("pre", bounds, x, cos_pad, sin_pad,
                 allw[p + "norm1.weight"], allw[p + "norm1.bias"],
                 allw[p + "attn.qkv.weight"], allw[p + "attn.qkv.bias"], q, k, v)
            a = zeros(K.CORES, cap, K.HC)
            call("attn", bounds, q, k, v, a)
            y = zeros(cap, R.HIDDEN)
            call("post", bounds, x, a,
                 allw[p + "attn.proj.weight"], allw[p + "attn.proj.bias"],
                 allw[p + "norm2.weight"], allw[p + "norm2.bias"],
                 allw[p + "mlp.linear_fc1.weight"], allw[p + "mlp.linear_fc1.bias"],
                 allw[p + "mlp.linear_fc2.weight"], allw[p + "mlp.linear_fc2.bias"], y)
            x = y
            if f"layer{layer}" in layer_ref:
                ref = layer_ref[f"layer{layer}"][:used]
                layer_out[f"layer{layer}"] = x[:used].float().clone()
                if args.save_dir:
                    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                    torch.save(x[:used].float(), Path(args.save_dir) / f"ref{gi}_layer{layer}.pt")
                print(f"  ref{gi} layer{layer} {json.dumps(stats(x[:used], ref))}", flush=True)
            if layer in R.DEEPSTACK_LAYERS:
                j = R.DEEPSTACK_LAYERS.index(layer)
                d = f"model.visual.deepstack_merger_list.{j}."
                out = zeros(cap // K.G, R.OUT_HIDDEN)
                call("merge_ds", bounds, x,
                     allw[d + "norm.weight"], allw[d + "norm.bias"],
                     allw[d + "linear_fc1.weight"], allw[d + "linear_fc1.bias"],
                     allw[d + "linear_fc2.weight"], allw[d + "linear_fc2.bias"], out)
                deeps[j].append(out[: used // 4].clone())
                if args.save_dir:
                    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                    torch.save(out[: used // 4].clone(), Path(args.save_dir) / f"ref{gi}_deep{j}.pt")
        if args.layers >= 27:
            out = zeros(cap // K.G, R.OUT_HIDDEN)
            call("merge", bounds, x,
                 allw["model.visual.merger.norm.weight"], allw["model.visual.merger.norm.bias"],
                 allw["model.visual.merger.linear_fc1.weight"], allw["model.visual.merger.linear_fc1.bias"],
                 allw["model.visual.merger.linear_fc2.weight"], allw["model.visual.merger.linear_fc2.bias"], out)
            mergers.append(out[: used // 4].clone())
            if args.save_dir:
                Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                torch.save(out[: used // 4].clone(), Path(args.save_dir) / f"ref{gi}_merger.pt")

    per = {}
    for row in calls:
        slot = per.setdefault(row["kernel"], {"calls": 0, "sim_ns": 0, "wall_s": 0.0})
        slot["calls"] += 1
        slot["sim_ns"] += row["sim_ns"]
        slot["wall_s"] = round(slot["wall_s"] + row["wall_s"], 2)
    sim_ns = sum(r["sim_ns"] for r in calls)
    result = {
        "case": case, "cap": cap, "layers": args.layers,
        "refs": [{"gh": r[0], "gw": r[1], "used": r[2], "cap": r[3]} for r in refs],
        "crun_path": "dsl_builder_direct",
        "calls": len(calls),
        "sim_total_ns": sim_ns,
        "sim_total_ms": round(sim_ns / 1e6, 3),
        "wall_s": round(sum(r["wall_s"] for r in calls), 1),
        "per_kernel": per,
        "graph": {name: graph_summary(builders[name].dump_path) for name in builders},
    }
    if mergers:
        got = torch.cat(mergers, 0)
        result["merger"] = stats(got, merger_ref[: got.shape[0]])
        for j in range(3):
            g = torch.cat(deeps[j], 0)
            result[f"deepstack_{j}"] = stats(g, deep_ref[j][: g.shape[0]])
    if layer_out:
        result["layer_checked"] = {k: stats(v, layer_ref[k][: v.shape[0]]) for k, v in layer_out.items()}
    suffix = args.tag or f"{case}_cap{cap}_l{args.layers}"
    out_path = Path(args.out) if args.out else ROOT / "logs" / f"crun_{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
