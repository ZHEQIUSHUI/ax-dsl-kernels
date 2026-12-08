"""Generate exact-length GPU references for the round-2 LoRA gates.

The first pass capped every reference at 1075 rows.  That is only a valid
runtime input while 1075 lies in the compiled tail window; for larger tiers it
is rejected by the runtime granule check.  This driver regenerates the missing
references at the natural real-input length.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
sys.path.insert(0, str(T / "scripts"))
import r2_crun  # noqa: E402

WANT = [
    (1536, 64), (1536, 128),
    (2304, 64), (2304, 128), (2560, 64), (2560, 128),
    (2816, 64), (2816, 128), (3072, 64), (3072, 128),
    (3328, 64), (3328, 128), (3584, 64), (3584, 128),
    (3840, 64), (3840, 128), (4096, 64), (4096, 128),
    (4352, 64), (4352, 128),
    (4608, None), (4608, 64), (4608, 128),
    (2304, None), (2560, None), (2816, None), (3328, None),
    (3584, None), (3840, None),
    (6656, None), (7680, None), (9728, None), (10752, None),
    (11776, None), (13824, None), (14848, None), (15872, None),
    (16640, 64), (16640, 128),
    (768, None),
]


def specs() -> list[dict]:
    out = []
    for tier, rank in WANT:
        source, capture = r2_crun.load_capture(tier)
        used = min(r2_crun.KNOWN_USED.get(tier, tier - 1),
                   r2_crun.capture_rows(capture))
        short = ("block" if rank is None else f"block_lora_r{rank}")
        dst = T / "ref_r2" / "gpu_exact" / f"{short}_{tier}.pt"
        if dst.exists():
            print(f"SKIP {dst}", flush=True)
            continue
        out.append({
            "tier": tier,
            "rank": rank,
            "used": used,
            "source": source,
            "pack": (None if rank is None else
                     (r2_crun.PACK64 if rank == 64 else r2_crun.PACK128)),
            "short": short,
            "raw": dst.with_suffix(".raw.pt"),
            "out": dst,
        })
    return out


def run(spec: dict, device: str) -> None:
    spec["out"].parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/data/junda/h3img/venv/bin/python", "-u",
        str(T / "scripts/gpu_ref_prefix_h3opt.py"),
        "--used", str(spec["used"]), "--source", str(spec["source"]),
        "--kind", f"r2x_{spec['short']}_{spec['tier']}",
        "--output", str(spec["raw"]), "--device", device,
    ]
    if spec["pack"] is not None:
        cmd += ["--pack", str(spec["pack"])]
    print("RUN", spec["short"], spec["tier"], "u", spec["used"], flush=True)
    cp = subprocess.run(cmd, cwd=str(T), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
    if cp.returncode != 0:
        print(f"FAIL {spec['short']} {spec['tier']}\n{cp.stdout[-2000:]}",
              flush=True)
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
    ap.add_argument("--devices", nargs="*", default=["cuda:0", "cuda:1"])
    args = ap.parse_args()
    work = specs()
    print(f"{len(work)} exact GPU refs", flush=True)
    buckets = [work[i::len(args.devices)] for i in range(len(args.devices))]

    def worker(device: str, items: list[dict]) -> None:
        for spec in items:
            run(spec, device)

    threads = [threading.Thread(target=worker, args=(dev, items))
               for dev, items in zip(args.devices, buckets)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
