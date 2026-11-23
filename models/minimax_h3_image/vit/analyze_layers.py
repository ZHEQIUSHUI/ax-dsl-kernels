"""Per-row cos/rel-L2 statistics for saved CRUN layer outputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
CASES = {"e1_one_ref": ROOT/"golden_new/e1_one_ref/layers",
         "n1_16x9": ROOT/"golden_new/out/n1_16x9/layers",
         "n2_9x16": ROOT/"golden_new/out/n2_9x16/layers",
         "n3_4x3": ROOT/"golden_new/out/n3_4x3/layers",
         "n4_21x9": ROOT/"golden_new/out/n4_21x9/layers"}

def stats(got, want):
    g = got.double().reshape(-1); w = want.double().reshape(-1)
    return {"cos": float((g*w).sum()/(g.norm()*w.norm())),
            "rel_l2": float((g-w).norm()/w.norm()), "max_abs": float((g-w).abs().max())}

def rows(got, want):
    g = got.double(); w = want.double()
    c = (g*w).sum(-1)/(g.norm(dim=-1)*w.norm(dim=-1)+1e-30)
    rel = (g-w).norm(dim=-1)/(w.norm(dim=-1)+1e-30)
    order = c.argsort()
    return {"min_row_cos": float(c.min()), "argmin_row": int(order[0]),
            "rows_lt_0.99": int((c < 0.99).sum()), "rows_lt_0.999": int((c < 0.999).sum()),
            "worst_rows": [int(i) for i in order[:12].tolist()],
            "last_16_row_cos": [float(x) for x in c[-16:].tolist()],
            "last_16_rel_l2": [float(x) for x in rel[-16:].tolist()],
            "last_512_row_cos_min": float(c[-512:].min()) if len(c) >= 512 else float(c.min()),
            "per_128_row_cos_min": [float(c[i:i+128].min()) for i in range(0, len(c), 128)]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    gdir = CASES[args.case]
    res = {"case": args.case, "dir": args.dir, "layers": {}}
    for L in map(int, args.layers.split(",")):
        p = Path(args.dir)/f"ref0_layer{L}.pt"
        if not p.exists():
            res["layers"][f"layer{L}"] = {"missing": str(p)}; continue
        got = torch.load(p, weights_only=True)
        want = torch.load(gdir/f"layer{L}.pt", weights_only=True)
        if got.shape != want.shape:
            want = want[:got.shape[0]]
        res["layers"][f"layer{L}"] = {"global": stats(got, want), **rows(got, want)}
        r = res["layers"][f"layer{L}"]
        print(f"layer{L} {json.dumps({'global': r['global'], 'min_row_cos': r['min_row_cos'], 'argmin_row': r['argmin_row'], 'rows_lt_0.99': r['rows_lt_0.99'], 'rows_lt_0.999': r['rows_lt_0.999']})}", flush=True)
    dest = Path(args.out) if args.out else ROOT/"logs"/f"rowstats_{args.case}.json"
    dest.write_text(json.dumps(res, indent=1))
    print("WROTE", dest)

if __name__ == "__main__":
    main()
