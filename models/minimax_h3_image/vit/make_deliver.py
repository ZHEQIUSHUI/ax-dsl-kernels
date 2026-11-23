"""Assemble $T/deliver: axmodels, manifest.json, weight list, SHA256SUMS."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "vit_axmodels"
OUT = ROOT / "deliver"
WEIGHTS = Path("/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors")

TIERS = [
    {"cap": 5120, "used_min": 4096, "used_max": 4608, "examples": ["64x64 (1024x1024 ref)", "64x72"]},
    {"cap": 8192, "used_min": 4609, "used_max": 7680, "examples": ["64x86 (4:3)", "64x114 (16:9)", "114x64 (portrait)", "64x120"]},
    {"cap": 12800, "used_min": 7681, "used_max": 12288, "examples": ["64x150 (21:9)", "64x192 (3:1)"]},
]
ALL_USED = "used = gh*gw, multiple of 128; min(gh,gw)=64; both sides even"

# (kernel, input name, shape expression, dtype, role)
SPECS = {
    "embed": {
        "purpose": "vision-vit-embed",
        "inputs": [
            ("sequence_bounds", "[3]", "int32", "runtime [0, used, CAP]"),
            ("px", "[CAP, 768]", "bf16", "host: patch_frames(pixel_values), row order = merge-block order"),
            ("w_patch", "[1152, 768]", "bf16", "weight: model.visual.patch_embed.proj.weight summed over T"),
            ("b_patch", "[1152]", "bf16", "weight: model.visual.patch_embed.proj.bias"),
            ("pos", "[CAP, 1152]", "bf16", "host: bilinear_pos_embed(48x48 table, gh, gw)"),
        ],
        "outputs": [("out", "[CAP, 1152]", "bf16", "patch tokens = px @ w_patch^T + b_patch + pos")],
    },
    "pre": {
        "purpose": "vision-vit-pre",
        "inputs": [
            ("sequence_bounds", "[3]", "int32", "runtime [0, used, CAP]"),
            ("x", "[CAP, 1152]", "bf16", "hidden state"),
            ("cos", "[CAP, 64]", "bf16", "host vision_rotary cos, first 36 cols valid, 64-wide for 128 B rows"),
            ("sin", "[CAP, 64]", "bf16", "host vision_rotary sin, same layout"),
            ("ln1_w", "[1152]", "bf16", "blocks.L.norm1.weight"),
            ("ln1_b", "[1152]", "bf16", "blocks.L.norm1.bias"),
            ("w_qkv", "[3456, 1152]", "bf16", "blocks.L.attn.qkv.weight"),
            ("b_qkv", "[3456]", "bf16", "blocks.L.attn.qkv.bias"),
        ],
        "outputs": [
            ("q_out", "[4, CAP, 288]", "bf16", "core c heads 4c..4c+3, Q*72^-0.5, seq-last"),
            ("k_out", "[4, CAP, 288]", "bf16", "core c heads 4c..4c+3, seq-last"),
            ("v_out", "[4, CAP, 288]", "bf16", "core c heads 4c..4c+3, seq-last"),
        ],
    },
    "attn": {
        "purpose": "vision-vit-attn",
        "inputs": [
            ("sequence_bounds", "[3]", "int32", "runtime [0, used, CAP]"),
            ("q_in", "[4, CAP, 288]", "bf16", "pre q_out"),
            ("k_in", "[4, CAP, 288]", "bf16", "pre k_out"),
            ("v_in", "[4, CAP, 288]", "bf16", "pre v_out"),
        ],
        "outputs": [("out", "[4, CAP, 288]", "bf16", "bidirectional softmax attention per head")],
        "notes": "keys stop at used; no mask. Key tile 128 rows, query block 512 rows.",
    },
    "post": {
        "purpose": "vision-vit-post",
        "inputs": [
            ("sequence_bounds", "[3]", "int32", "runtime [0, used, CAP]"),
            ("x", "[CAP, 1152]", "bf16", "same x given to pre"),
            ("attn", "[4, CAP, 288]", "bf16", "attn out; the kernel sums the four core planes"),
            ("w_o", "[1152, 1152]", "bf16", "blocks.L.attn.proj.weight"),
            ("b_o", "[1152]", "bf16", "blocks.L.attn.proj.bias"),
            ("ln2_w", "[1152]", "bf16", "blocks.L.norm2.weight"),
            ("ln2_b", "[1152]", "bf16", "blocks.L.norm2.bias"),
            ("w_up", "[4304, 1152]", "bf16", "blocks.L.mlp.linear_fc1.weight"),
            ("b_up", "[4304]", "bf16", "blocks.L.mlp.linear_fc1.bias"),
            ("w_down", "[1152, 4304]", "bf16", "blocks.L.mlp.linear_fc2.weight"),
            ("b_down", "[1152]", "bf16", "blocks.L.mlp.linear_fc2.bias"),
        ],
        "outputs": [("out", "[CAP, 1152]", "bf16", "x + attn_proj + gelu_tanh(mlp)")],
    },
    "merge": {
        "purpose": "vision-vit-merge",
        "inputs": [
            ("sequence_bounds", "[3]", "int32", "runtime [0, used, CAP]"),
            ("x", "[CAP, 1152]", "bf16", "hidden after layer 26"),
            ("norm_w", "[1152]", "bf16", "model.visual.merger.norm.weight"),
            ("norm_b", "[1152]", "bf16", "model.visual.merger.norm.bias"),
            ("w0", "[4608, 4608]", "bf16", "model.visual.merger.linear_fc1.weight"),
            ("b0", "[4608]", "bf16", "model.visual.merger.linear_fc1.bias"),
            ("w2", "[5120, 4608]", "bf16", "model.visual.merger.linear_fc2.weight"),
            ("b2", "[5120]", "bf16", "model.visual.merger.linear_fc2.bias"),
        ],
        "outputs": [("out", "[CAP/4, 5120]", "bf16", "row k = 2x2 block k, official image_embeds order")],
        "notes": "LayerNorm over 1152 BEFORE the 2x2 shuffle to 4608.",
    },
    "merge_ds": {
        "purpose": "vision-vit-merge-ds",
        "inputs": [
            ("sequence_bounds", "[3]", "int32", "runtime [0, used, CAP]"),
            ("x", "[CAP, 1152]", "bf16", "hidden after layer 8/16/24"),
            ("norm_w", "[4608]", "bf16", "deepstack_merger_list.J.norm.weight"),
            ("norm_b", "[4608]", "bf16", "deepstack_merger_list.J.norm.bias"),
            ("w0", "[4608, 4608]", "bf16", "deepstack_merger_list.J.linear_fc1.weight"),
            ("b0", "[4608]", "bf16", "deepstack_merger_list.J.linear_fc1.bias"),
            ("w2", "[5120, 4608]", "bf16", "deepstack_merger_list.J.linear_fc2.weight"),
            ("b2", "[5120]", "bf16", "deepstack_merger_list.J.linear_fc2.bias"),
        ],
        "outputs": [("out", "[CAP/4, 5120]", "bf16", "deepstack features in official order")],
        "notes": "LayerNorm over 4608 AFTER the 2x2 shuffle.",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_manifest() -> dict:
    from safetensors import safe_open

    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        tensors = {n: {"shape": list(f.get_slice(n).get_shape()), "dtype": str(f.get_slice(n).get_dtype())}
                   for n in f.keys()}
    sys.path.insert(0, str(OUT))
    import host_ref as R
    return {
        "path": str(WEIGHTS),
        "bytes": WEIGHTS.stat().st_size,
        "sha256": sha256(WEIGHTS),
        "reuse": True,
        "note": "Existing released BF16 visual tower; kernels consume a subset as runtime inputs. "
                "The host sums patch_embed.proj.weight over the temporal axis; pos_embed stays host-side.",
        "tensor_names_used": R.weight_tensor_names(),
        "tensor_shapes": {n: tensors[n] for n in R.weight_tensor_names()},
        "host_computed": {
            "pos": "bilinear_pos_embed(model.visual.pos_embed.weight, gh, gw)",
            "cos_sin": "vision_rotary(gh, gw), zero-padded to 64 columns",
        },
    }


def main() -> None:
    axdir = OUT / "axmodels"
    axdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "h3vit-vision-vit-runtime-grid",
        "chip": "AX8860",
        "npu_cores": 4,
        "dtype": "bfloat16",
        "patch_size": 16,
        "hidden": 1152,
        "heads": 16,
        "head_dim": 72,
        "depth": 27,
        "merged_width": 5120,
        "grid_constraint": ALL_USED,
        "sequence_bounds": "[0, used, CAP] int32",
        "granule_patch_rows": 128,
        "granule_query_rows": 512,
        "flush_pad_rows": 512,
        "flush_reason": "Each core appends one harmless iteration in the padded tail; "
                        "the simulator otherwise drops its last outstanding DDR store. "
                        "Hence CAP >= ceil(used/512)*512 + 512.",
        "accuracy_fix": {
            "date": "2026-11-22",
            "abi_changed": False,
            "root_cause": "AX8860 AxDiv(int32, output_rounding=3) truncates exact "
                          "quotients to k-1 (4096/128 -> 31), so vit_attn skipped the "
                          "last 128-row key block and round-robin tail counts were off.",
            "fix": "epsilon-guarded tile division in kernels/vit_kernels.py; no IO/ABI change",
            "e1_64x64_crun": {
                "layer0": {"cos": 0.99998647, "rel_l2": 0.00520198, "min_row_cos": 0.99995721},
                "layer1": {"cos": 0.99994273, "rel_l2": 0.01070303, "min_row_cos": 0.99979247},
                "layer2": {"cos": 0.99990590, "rel_l2": 0.01372094, "min_row_cos": 0.99968895},
            },
            "n1_64x114_crun_layer0": {"cos": 0.99998639, "rel_l2": 0.00521771,
                                       "min_row_cos": 0.99994712},
        },
        "kernel_count": 6,
        "kernels": {},
        "tiers": [],
        "weights": weight_manifest(),
        "host_order": [
            "embed(sequence_bounds, px, w_patch, b_patch, pos) -> x",
            "for L in 0..26: pre(x, cos, sin, ln1, w_qkv, b_qkv) -> q,k,v; "
            "attn(q,k,v) -> a; post(x, a, w_o, b_o, ln2, w_up, w_down) -> x",
            "after L=8:  merge_ds(x, deepstack_merger_list.0.*) -> deep0",
            "after L=16: merge_ds(x, deepstack_merger_list.1.*) -> deep1",
            "after L=24: merge_ds(x, deepstack_merger_list.2.*) -> deep2",
            "after L=26: merge(x, merger.*) -> image_embeds",
        ],
    }
    for name, spec in SPECS.items():
        manifest["kernels"][name] = {
            "purpose": spec["purpose"],
            "inputs": [{"name": n, "shape": s, "dtype": d, "role": r} for n, s, d, r in spec["inputs"]],
            "outputs": [{"name": n, "shape": s, "dtype": d, "role": r} for n, s, d, r in spec["outputs"]],
            "notes": spec.get("notes", ""),
        }
    for tier in TIERS:
        cap = tier["cap"]
        src = BUILD / f"cap{cap}"
        mpath = src / f"manifest_cap{cap}.json"
        if not mpath.exists():
            raise SystemExit(f"missing {mpath}; compile tier {cap}")
        rec = json.loads(mpath.read_text())
        t = dict(tier)
        t["used_range"] = [tier["used_min"], tier["used_max"]]
        t["files"] = []
        for k in rec["kernels"]:
            dst = axdir / k["file"]
            shutil.copy2(src / k["file"], dst)
            scope = dict(manifest["kernels"][k["kernel"]])
            t["files"].append({
                "kernel": k["kernel"],
                "purpose": k["purpose"],
                "file": f"axmodels/{dst.name}",
                "bytes": dst.stat().st_size,
                "sha256": sha256(dst),
                "inputs": scope["inputs"],
                "outputs": scope["outputs"],
            })
        manifest["tiers"].append(t)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {OUT/'manifest.json'}")

    lines = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts:
            lines.append(f"{sha256(p)}  {p.relative_to(OUT)}")
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT/'SHA256SUMS'} ({len(lines)} files)")


if __name__ == "__main__":
    main()
