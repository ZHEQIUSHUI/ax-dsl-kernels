"""Assemble release_add/axmodels and manifest.json from compiled artifacts."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "release_add" / "axmodels"


def parse(path: Path) -> dict:
    m = onnx.load(str(path), load_external_data=False)
    first = m.graph.input[0]
    shape = [d.dim_value for d in first.type.tensor_type.shape.dim]
    names = [i.name for i in m.graph.input]
    parts = path.name.split(".")
    if len(parts) >= 3 and parts[-2] == "compiled":
        key = parts[-3]
    else:
        key = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": path, "shape": shape, "input_names": names,
            "cache_key": key, "bytes": path.stat().st_size}


def copy_entry(rec: dict, purpose: str, shape_text: str, **extra) -> dict:
    target = RELEASE / rec["path"].name
    if not target.exists():
        shutil.copy2(rec["path"], target)
    return {
        "file": target.name,
        "kernel": rec["path"].name.split(".")[0],
        "purpose": purpose,
        "shape": shape_text,
        "cache_key": rec["cache_key"],
        "bytes": target.stat().st_size,
        **extra,
    }


def main() -> None:
    RELEASE.mkdir(parents=True, exist_ok=True)
    models = []

    text_dir = ROOT / "build" / "text_axmodels_v3"
    text_manifest = json.loads((text_dir / "manifest.json").read_text())
    text_files = {}
    for row in text_manifest["models"]:
        path = Path(row["path"])
        local = text_dir / path.name
        if local.exists():
            path = local
        rec = parse(path)
        rec["has_history"] = row.get("has_history")
        rec["deepstack"] = row.get("deepstack")
        text_files[row["kernel"]] = text_files.get(row["kernel"], []) + [rec]
    for rec in text_files["vocab_embedding_kernel"]:
        models.append(copy_entry(rec, "text-vocab-embedding-paged",
                                 "padded 256-token page, vocab 151936x5120"))
    for rec in text_files["mlp_kernel"]:
        models.append(copy_entry(rec, "text-mlp-paged", "padded 256-token page"))
    for rec in text_files["flash_attn_with_kvcache"]:
        deep = "post_residual_addition" in rec["input_names"]
        purpose = "text-attention-paged-deepstack" if deep else "text-attention-paged"
        history = rec.get("has_history")
        first_page = {False: "has_history=False", True: "has_history=True"}.get(
            history, f"has_history={history}")
        models.append(copy_entry(
            rec, purpose,
            f"padded 256-token page, 32-page KV, {first_page}, "
            f"{'deepstack' if deep else 'no-deepstack'}",
            has_history=history))

    vit_dir = ROOT / "build" / "vit_axmodels"
    if (vit_dir / "vit_manifest.json").exists():
        for row in json.loads((vit_dir / "vit_manifest.json").read_text())["stages"]:
            rec = parse(Path(row["axmodel"]))
            models.append(copy_entry(
                rec, "vision-vit", f"stage {row['stage']}, grid 64"))

    for path in sorted((ROOT / "build" / "vae_axmodels").glob("*.axmodel")):
        models.append(copy_entry(parse(path), "image-vae-encode",
                                 "padded 1x3x256x256 tile: encoder + quant_conv"))

    context_root = ROOT / "build" / "context_proj_axmodels"
    if context_root.exists():
        for path in sorted(context_root.glob("*.axmodel")):
            models.append(copy_entry(parse(path), "dit-context-proj",
                                     "256-row page, [256,5120] x [5376,5120] + bias -> [256,5376]"))

    for directory, lora in (("dit_axmodels", False), ("dit_axmodels_lora", True)):
        root = ROOT / "build" / directory
        if not root.exists():
            continue
        for path in sorted(root.glob("*.axmodel")):
            rec = parse(path)
            kernel = rec["path"].name.split(".")[0]
            s = rec["shape"][0] if rec["shape"] else 0
            if kernel == "minimax_h3_dit_block_kernel":
                purpose = "dit-block-edit-lora" if lora else "dit-block-edit"
                shape_text = f"padded {s}, M=2 edit, runtime bounds [0,used,{s}], R64 LoRA" if lora else \
                             f"padded {s}, M=2 edit, runtime bounds [0,used,{s}]"
            elif kernel == "minimax_h3_image_final_layer_kernel":
                purpose = "dit-final-edit"
                shape_text = f"padded {s}, M=2 edit"
            elif kernel == "minimax_h3_token_refiner_kernel":
                purpose = "dit-refiner"
                shape_text = (f"{s}-row refiner buffer for runtime text lengths"
                              if s == 512 else f"{s}-row refiner buffer")
            elif kernel == "minimax_h3_rmsnorm_kernel":
                purpose = "dit-refiner-norm"
                shape_text = f"{s}-row refiner RMSNorm"
            else:
                continue
            models.append(copy_entry(rec, purpose, shape_text))

    t2i_long = ROOT / "build" / "t2i_long_axmodels"
    if t2i_long.exists():
        for path in sorted(t2i_long.glob("*.axmodel")):
            rec = parse(path)
            kernel = rec["path"].name.split(".")[0]
            if kernel == "minimax_h3_dit_block_kernel":
                models.append(copy_entry(
                    rec, "dit-block",
                    "1024x1024 arbitrary prompt: runtime sequence, padded 5120"))
            elif kernel == "minimax_h3_image_final_layer_kernel":
                models.append(copy_entry(
                    rec, "dit-final",
                    "1024x1024 arbitrary prompt: runtime sequence, padded 5120"))

    t2i_tiers = ROOT / "build" / "t2i_tiers_axmodels"
    if t2i_tiers.exists():
        for path in sorted(t2i_tiers.glob("*.axmodel")):
            rec = parse(path)
            tier = rec["shape"][0] if rec["shape"] else 0
            kernel = rec["path"].name.split(".")[0]
            if kernel == "minimax_h3_dit_block_kernel":
                models.append(copy_entry(
                    rec, "dit-block",
                    f"1024x1024 arbitrary prompt: runtime sequence, padded {tier}"))
            elif kernel == "minimax_h3_image_final_layer_kernel":
                models.append(copy_entry(
                    rec, "dit-final",
                    f"1024x1024 arbitrary prompt: runtime sequence, padded {tier}"))

    base_manifest_path = Path(
        "/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860/axmodels/manifest.json")
    if base_manifest_path.exists():
        base = json.loads(base_manifest_path.read_text())["models"]
        for row in models:
            matches = [b for b in base
                       if b.get("purpose") == row["purpose"] and b.get("shape") == row["shape"]]
            if matches:
                row["duplicate_of_release"] = True
                row["same_cache_key_as_release"] = any(
                    b.get("cache_key") == row["cache_key"] for b in matches)
            else:
                row["duplicate_of_release"] = False

    manifest = {"models": models}
    (RELEASE / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"entries": len(models), "bytes": sum(m["bytes"] for m in models)}, indent=1))
    for m in models:
        print(m["purpose"], m["shape"], m["file"][:24], m["bytes"])


if __name__ == "__main__":
    main()
