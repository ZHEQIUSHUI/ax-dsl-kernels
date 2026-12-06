"""Recompute old-kernel row metrics from archived round-4/6 CRUN outputs.

The simulator is the same for old and new; saving the old simulation avoids a
second multi-minute to multi-hour run per tier.  Only archived outputs that
were produced at exactly the same used length are used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

T = Path("/data/junda/work/qsmall/h3opt")
P = Path("/data/junda/work/qsmall/h3perf")
CP = T / "cp_out"
sys.path.insert(0, str(T / "scripts"))
import r2_crun_matrix as M  # noqa: E402

# (short, tier, rank, archived output, used)
ARCHIVE = []
for tier, used, base, r64, r128 in [
    (512, 307, "round4_base_512_51", "round4_lora_r64_512", "round4_lora_r128_512"),
    (768, 556, "round4_base_768_300", "round4_lora_r64_768", "round4_lora_r128_768"),
    (2048, 2000, "round4_base_2048", "round4_lora_r64_2048", "round4_lora_r128_2048"),
    (3072, 3000, "round4_base_3072", "round4_lora_r64_3072", "round4_lora_r128_3072"),
    (4096, 4000, "round4_base_4096", "round4_lora_r64_4096", "round4_lora_r128_4096"),
    (5632, 4732, "round6_base_5632_g1024_u4732",
     "round6_r64_5632_g1024_u4732", "round6_r128_5632_g1024_u4732"),
    (8704, 8091, "round6_base_8704_g1024_u8091",
     "round6_r64_8704_g1024_u8091", "round6_r128_8704_g1024_u8091"),
    (16640, 16435, "round4_base_16640",
     "round4_lora_r64_16640", "round4_lora_r128_16640"),
    (1536, 1281, None, "round6_r64_1536_g256_u1281",
     "round6_r128_1536_g256_u1281"),
    (4608, 4353, None, "round6_r64_4608_g256_u4353",
     "round6_r128_4608_g256_u4353"),
]:
    for rank, name in [(None, base), (64, r64), (128, r128)]:
        if name:
            ARCHIVE.append((tier, rank, used, P / "crun_out" / name / "output.pt"))
# 1792-old was saved by the round-9 pair-tail run rather than a round4 dir.
ARCHIVE.append((1792, None, 1791, P / "crun_out" / "round9_1792_u1791_pairtail.out.pt"))


GRANULE = {}
for e in json.load(open(T / "release_manifest.json"))["models"]:
    if e["file"].startswith("dit/block/"):
        t = int(e["file"].split("seq")[-1].split(".")[0])
        import re
        m = re.search(r"granule (\d+)", e.get("shape", ""))
        if m:
            GRANULE[t] = int(m.group(1))


def ref_tensor(cat: str, tier: int, rank: int | None) -> tuple[torch.Tensor, int]:
    ref = M.exact_reference(cat, tier)
    if ref is None:
        raise SystemExit(f"no exact ref for {cat} {tier}")
    key = "base_output" if rank is None else f"lora_output_r{rank}"
    d = torch.load(ref, map_location="cpu", weights_only=False)
    if isinstance(d, dict):
        t = d.get(key)
        if t is None:
            t = d.get("output", d.get("base_output"))
    else:
        t = d
    if t is None:
        raise SystemExit(f"no {key} in {ref}")
    return t.float().reshape(-1, t.shape[-1]), ref


def main() -> None:
    written = 0
    for tier, rank, used, path in ARCHIVE:
        if not path.exists():
            print("MISS", path, flush=True)
            continue
        cat = ("dit/block" if rank is None
               else f"dit/block_lora_r{rank}")
        short = M.SHORT[cat]
        out = CP / f"r2_old_{short}_{tier}.json"
        if out.exists():
            continue
        try:
            want, ref_path = ref_tensor(cat, tier, rank)
        except SystemExit as exc:
            print("SKIP", cat, tier, exc, flush=True)
            continue
        got = torch.load(path, map_location="cpu", weights_only=False)
        t = got.get("output") if isinstance(got, dict) else got
        t = t.float().reshape(-1, t.shape[-1])
        n = min(used, len(want), len(t))
        a = t[:n]
        b = want[:n]
        rows = F.cosine_similarity(a, b, dim=-1)
        global_cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rel_l2 = ((a - b).norm() / b.norm()).item()
        granule = GRANULE[tier]
        padded = tier
        tail_start = padded - granule if used > padded - granule else max(0, used - 51)
        tail = rows[tail_start:n]
        result = {
            "source": str(path),
            "note": "row metrics recomputed offline from archived old-kernel output",
            "used": n, "padded": padded, "granule": granule,
            "tail_start": tail_start,
            "reference": str(ref_path),
            "vs_gpu": {
                "global_cos": global_cos,
                "rel_l2": rel_l2,
                "max_abs": (a - b).abs().max().item(),
                "tail_start": tail_start,
                "tail_rows": int(len(tail)),
                "tail_min_row_cos": tail.min().item(),
                "tail_mean_row_cos": tail.mean().item(),
                "tail_rows_below_0.999": int((tail < 0.999).sum()),
                "min_row_cos": rows.min().item(),
                "rows_below_0.999": int((rows < 0.999).sum()),
                "worst_row": int(rows.argmin()),
            },
        }
        out.write_text(json.dumps(result, indent=1) + "\n")
        written += 1
        print(f"OK {out.name} cos={global_cos:.8f} bad={result['vs_gpu']['rows_below_0.999']}",
              flush=True)
    print(f"wrote {written}", flush=True)


if __name__ == "__main__":
    main()
