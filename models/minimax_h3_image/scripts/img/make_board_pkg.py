"""Assemble the deployable runner and generate the payload/axmodel manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "board_pkg"))
    parser.add_argument("--payload", default=str(ROOT / "payload"))
    parser.add_argument("--hash-payload", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    payload = Path(args.payload)
    runner = out / "runner"
    vae = runner / "h3img_image_vae"
    vae.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "scripts" / "run_t2i_npu.py", runner / "run_t2i_npu.py")
    shutil.copy2(ROOT / "scripts" / "board_smoke.py", runner / "board_smoke.py")
    shutil.copy2(ROOT / "scripts" / "payload_io.py", runner / "payload_io.py")
    shutil.copy2(ROOT / "scripts" / "run_text_npu.py", runner / "run_text_npu.py")
    shutil.copy2(ROOT / "scripts" / "run_service_npu.py", runner / "run_service_npu.py")
    shutil.copy2(ROOT / "scripts" / "board_service_run.sh", runner / "board_service_run.sh")
    shutil.copy2(ROOT / "scripts" / "board_service_client.py", runner / "board_service_client.py")
    shutil.copy2(ROOT / "scripts" / "probe_text_cache_keys.py", runner / "probe_text_cache_keys.py")
    shutil.copy2(ROOT / "scripts" / "board_text_run.sh", runner / "board_text_run.sh")
    shutil.copy2(ROOT / "scripts" / "key_debug.py", runner / "key_debug.py")
    shutil.copy2(ROOT / "scripts" / "board_prompt_to_png.sh", runner / "board_prompt_to_png.sh")
    shutil.copy2(ROOT / "scripts" / "board_vae_batch_check.py", runner / "board_vae_batch_check.py")
    shutil.copy2(ROOT / "scripts" / "board_det_block.py", runner / "board_det_block.py")
    shutil.copy2(
        ROOT / "scripts" / "run_full_1024_measured_v3.sh",
        runner / "run_full_1024_measured_v3.sh",
    )
    for path in (
        runner / "board_text_run.sh",
        runner / "run_full_1024_measured_v3.sh",
        runner / "board_service_run.sh",
    ):
        path.chmod(0o755)
    source_vae = ROOT / "npu" / "axnn" / "axnn" / "dsl" / "kernels" / "minimax_h3_image_vae"
    for path in sorted(source_vae.glob("*.py")):
        shutil.copy2(path, vae / path.name)

    # Keep the launch wrappers next to the runner.  The generic sgl_kernel_axera
    # __init__ pulls in unrelated kernels and is deliberately replaced with an
    # empty package marker; MiniMax-H3 itself only needs runtime.py.
    source_sgl = ROOT / "npu" / "sgl-kernel-axera" / "python" / "sgl_kernel_axera"
    sgl = runner / "sgl_kernel_axera"
    h3 = sgl / "minimax_h3"
    h3_image = sgl / "minimax_h3_image"
    h3.mkdir(parents=True, exist_ok=True)
    h3_image.mkdir(parents=True, exist_ok=True)
    (sgl / "__init__.py").write_text("")
    shutil.copy2(source_sgl / "runtime.py", sgl / "runtime.py")
    for name in ("__init__.py", "kernels.py", "dense_attn_kernel.py", "sol_attn_kernel.py", "projection.py"):
        shutil.copy2(source_sgl / "minimax_h3" / name, h3 / name)
    shutil.copy2(source_sgl / "minimax_h3_image" / "__init__.py", h3_image / "__init__.py")
    shutil.copy2(source_sgl / "minimax_h3_image" / "kernels.py", h3_image / "kernels.py")

    # Text-encoder kernels and the streaming runtime live in the same runner
    # directory so the board only needs one PYTHONPATH entry.
    for name in ("h3_text_kernels", "h3img_text"):
        target = runner / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            ROOT / "npu" / ("sgl-kernel-axera" if name == "h3_text_kernels" else "sglang_axera")
            / "python" / name,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    text_ids = torch.load(ROOT / "ref" / "text_1024.pt", map_location="cpu", weights_only=False)
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    torch.save({"input_ids": text_ids["input_ids"]}, out / "inputs" / "text_ids.pt")

    payload_files = []
    for path in sorted(payload.rglob("*")):
        if not path.is_file():
            continue
        row = {
            "path": str(path.relative_to(payload)),
            "bytes": path.stat().st_size,
        }
        if args.hash_payload:
            row["sha256"] = sha256(path)
        payload_files.append(row)
        if len(payload_files) % 10 == 0:
            print(f"[manifest] {len(payload_files)} payload files", flush=True)

    audit = json.loads((ROOT / "logs" / "payload_audit.json").read_text())
    checks = [check for block in audit for check in block["checks"]]
    manifest = {
        "scope": "MiniMax-H3-Image DiT + image VAE, 1024x1024, S=1280, used=1075",
        "text_encoder": "included; runner/run_text_npu.py streams 50 NVFP4 layers from stdin",
        "payload": {
            "bundled": False,
            "copy_or_symlink_to": "H3IMG_PAYLOAD=/path/to/payload",
            "total_bytes": sum(row["bytes"] for row in payload_files),
            "files": payload_files,
        },
        "payload_audit": {
            "source": "logs/payload_audit.json",
            "blocks": len(audit),
            "projection_checks": len(checks),
            "cos_min": min(check["cos"] for check in checks),
            "cos_mean": sum(check["cos"] for check in checks) / len(checks),
            "cos_max": max(check["cos"] for check in checks),
            "rel_l2_mean": sum(check["rel_l2"] for check in checks) / len(checks),
        },
        "axmodels": json.loads((out / "axmodels" / "manifest.json").read_text())
        if (out / "axmodels" / "manifest.json").exists()
        else {"status": "not compiled yet"},
        "axmodels_text": json.loads((out / "axmodels_text" / "manifest.json").read_text())
        if (out / "axmodels_text" / "manifest.json").exists()
        else {"status": "not compiled yet"},
    }
    (out / "payload_manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.copy2(ROOT / "logs" / "payload_audit.json", out / "payload_audit.json")
    print(json.dumps({key: manifest[key] for key in ("scope", "payload_audit")}, indent=1))


if __name__ == "__main__":
    main()
