"""Build manifest.json for the qwen35_moe_sgl adapter from board iojson output.

    python make_manifest.py <io.json> <out_dir>

Set OMIT_ROLES to a comma-separated role list to leave kernels out of the
manifest (the board package ships without mtp.m8: the SDK V0.5.1 runtime
loads it but RunSync fails with 0x8006008a for ntok >= 2).

io.json is the board runtime's IO table of every delivered .axmodel (tools/iojson).
"""
import json
import os
import sys
from pathlib import Path

ROLES = {
    "decode":          "sgl35_decode.axmodel",
    "prefill.gdn":     "sgl35_gdn.axmodel",
    "prefill.attn":    "sgl35_flash.axmodel",
    "prefill.moe":     "sgl35_moe4096.axmodel",
    "prefill.padding": "sgl35_padding.axmodel",
    "lm_head.gemm":    "mul_mat_mx4_n248320_k2048_npu4.axmodel",
    "lm_head.draft":   "qwen35_lm_head_draft_n65536_k2048_npu4.axmodel",
    "lm_head.topk":    "lm_head_topk_n248320_k2048_t1024_c4_npu4.axmodel",
    "decode.verify":   "qwen35_verify_t4.axmodel",
    "gdn.apply":       "sgl35_gdn_apply.axmodel",
    "mtp.t1":          "qwen35_mtp_t1.axmodel",
    "mtp.m8":          "qwen35_mtp_m8.axmodel",
    "mtp.m4":          "qwen35_mtp_m4.axmodel",
    "mtp.prompt":      "qwen35_mtp_prompt.axmodel",
    "mtp.chain":       "qwen35_mtp_chain3_npu4.axmodel",
    "mtp.chain2":      "qwen35_mtp_chain2_npu4.axmodel",
    "vit":             "qwen35_35b_a3b_vit3072_npu4.axmodel",
    # fp835 prefill buckets mirrored from main.
    "prefill.gdn128":   "sgl35_gdn128.axmodel",
    "prefill.attn128":  "sgl35_flash128.axmodel",
    "prefill.gdn3840":  "sgl35_gdn3840.axmodel",
    "prefill.gdn4096":  "sgl35_gdn4096.axmodel",
    "prefill.attn3840": "sgl35_flash3840.axmodel",
    "prefill.attn4096": "sgl35_flash4096.axmodel",
    "prefill.moev":     "sgl35_moe4096v.axmodel",
}


def entry(io, file):
    v = io[file]
    e = {"file": file}
    for k in ("in", "out"):
        e[k] = [{"name": n, "bytes": b, "dtype": d, "shape": list(s)} for n, b, d, s in v[k]]
    return e


io = json.load(open(sys.argv[1]))
out = Path(sys.argv[2])
omit = {r for r in os.environ.get("OMIT_ROLES", "").split(",") if r}
kernels = {r: entry(io, f) for r, f in ROLES.items() if r not in omit and f in io}
man = {"format": 1, "model": "qwen35_moe_sgl", "context": int(os.environ.get("CTX", "262144")), "cores": 4,
       "params": {}, "kernels": kernels}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
for r, k in kernels.items():
    print(r, k["file"], len(k["in"]), len(k["out"]))
