"""Build exact GPU references for the bounded round-2 block gate.

Dense DiT attention is bidirectional, so a captured 16k output prefix is not a
valid reference for a shorter run.  This driver reruns the real captured prefix
through the GPU block using the same NVFP4-dequantized weights and real LoRA
pack as CRUN.  Two workers, one per RTX 4090, keep the generation bounded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
sys.path.insert(0, str(T / "scripts"))

import r2_crun  # noqa: E402


def specs(cap: int) -> list[dict]:
    rows = json.load(open(T / "release_manifest.json"))["models"]
    out = []
    for entry in rows:
        cat = entry["file"].rsplit("/", 1)[0]
        if cat not in ("dit/block", "dit/block_lora_r64", "dit/block_lora_r128"):
            continue
        tier = int(entry["file"].split("seq")[-1].split(".")[0])
        if tier == 1280:
            continue  # Both 1280 deliverables already have full-length gates.
        source, capture = r2_crun.load_capture(tier)
        used = min(r2_crun.KNOWN_USED.get(tier, tier - 1),
                   r2_crun.capture_rows(capture), cap)
        rank = 64 if cat.endswith("r64") else (128 if cat.endswith("r128") else None)
        if rank is None and used == r2_crun.capture_rows(capture):
            continue  # The capture output itself is already an exact run.
        short = cat.split("/")[-1]
        pack = None
        if rank == 64:
            pack = r2_crun.PACK64
        elif rank == 128:
            pack = r2_crun.PACK128
        out.append({
            "category": cat,
            "short": short,
            "tier": tier,
            "rank": rank,
            "used": used,
            "source": source,
            "pack": pack,
            "raw": T / "ref_r2" / "gpu" / f"{short}_{tier}.raw.pt",
            "out": T / "ref_r2" / "gpu" / f"{short}_{tier}.pt",
        })
    return out


def run_spec(spec: dict, device: str) -> None:
    if spec["out"].exists():
        print(f"SKIP {spec['short']} {spec['tier']} {spec['out']}", flush=True)
        return
    spec["raw"].parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/data/junda/h3img/venv/bin/python", "-u",
        str(T / "scripts/gpu_ref_prefix_h3opt.py"),
        "--used", str(spec["used"]), "--source", str(spec["source"]),
        "--kind", f"r2_{spec['short']}_{spec['tier']}",
        "--output", str(spec["raw"]), "--device", device,
    ]
    if spec["pack"] is not None:
        cmd += ["--pack", str(spec["pack"])]
    cp = subprocess.run(cmd, cwd=str(T), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
    if cp.returncode != 0:
        print(f"FAIL {spec['short']} {spec['tier']}\n{cp.stdout[-2000:]}", flush=True)
        return
    import torch

    raw = torch.load(spec["raw"], map_location="cpu", weights_only=False)
    key = (f"lora_output_r{spec['rank']}" if spec["rank"] is not None
           else "base_output")
    torch.save({key: raw["output"].float().contiguous(), "used": spec["used"]},
               spec["out"])
    spec["raw"].unlink(missing_ok=True)
    print(f"OK {spec['short']} {spec['tier']} u={spec['used']} {spec['out']}",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=1075)
    ap.add_argument("--devices", nargs="*", default=["cuda:0", "cuda:1"])
    args = ap.parse_args()
    work = specs(args.cap)
    print(f"{len(work)} GPU reference jobs", flush=True)
    buckets = [work[i::len(args.devices)] for i in range(len(args.devices))]

    def worker(device: str, items: list[dict]) -> None:
        for spec in items:
            run_spec(spec, device)

    threads = [threading.Thread(target=worker, args=(device, bucket))
               for device, bucket in zip(args.devices, buckets)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
