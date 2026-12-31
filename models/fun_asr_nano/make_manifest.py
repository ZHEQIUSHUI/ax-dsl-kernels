#!/usr/bin/env python3
"""Generate manifest.json and kernels.md5 for Fun-ASR-Nano-2512 (4-core AX8860)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KDIR = Path(os.environ.get("FUNASR_KDIR", str(HERE / "kernels")))
sys.path.insert(0, str(HERE.parents[1] / "tools/manifest"))
import onnx  # noqa: E402
import mkmanifest  # noqa: E402
from onnx_io import entry  # noqa: E402

FILES = {
    "audio.enc": "fun_asr_nano_audio_enc_bf16_npu4.axmodel",
    "prefill": "fun_asr_nano_prefill256_mx8_c4096_npu4.axmodel",
    "decode": "fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.axmodel",
}


def io_of(path: Path):
    m = onnx.load(str(path), load_external_data=False)
    return (
        mkmanifest.io_entries([entry(v) for v in m.graph.input]),
        mkmanifest.io_entries([entry(v) for v in m.graph.output]),
    )


PARAMS = {
    "attn": {
        "ln1":    {"gguf": "attn_norm.weight",    "convert": "tensor",       "bytes": 4096,    "dtype": 3,  "shape": [1024]},
        "w_q":    {"gguf": "attn_q.weight",       "convert": "mxfp8",        "bytes": 2097152, "dtype": 11, "shape": [2048, 1024]},
        "s_q":    {"gguf": "attn_q.weight",       "convert": "mxfp8_scales", "bytes": 65536,   "dtype": 1,  "shape": [2048, 32]},
        "w_k":    {"gguf": "attn_k.weight",       "convert": "mxfp8",        "bytes": 1048576, "dtype": 11, "shape": [1024, 1024]},
        "s_k":    {"gguf": "attn_k.weight",       "convert": "mxfp8_scales", "bytes": 32768,   "dtype": 1,  "shape": [1024, 32]},
        "w_v":    {"gguf": "attn_v.weight",       "convert": "mxfp8",        "bytes": 1048576, "dtype": 11, "shape": [1024, 1024]},
        "s_v":    {"gguf": "attn_v.weight",       "convert": "mxfp8_scales", "bytes": 32768,   "dtype": 1,  "shape": [1024, 32]},
        "q_norm": {"gguf": "attn_q_norm.weight",  "convert": "tensor",       "bytes": 512,     "dtype": 3,  "shape": [128]},
        "k_norm": {"gguf": "attn_k_norm.weight",  "convert": "tensor",       "bytes": 512,     "dtype": 3,  "shape": [128]},
        "w_o":    {"gguf": "attn_output.weight",  "convert": "mxfp8",        "bytes": 2097152, "dtype": 11, "shape": [1024, 2048]},
        "s_o":    {"gguf": "attn_output.weight",  "convert": "mxfp8_scales", "bytes": 65536,   "dtype": 1,  "shape": [1024, 64]},
        "ln2":    {"gguf": "ffn_norm.weight",     "convert": "tensor",       "bytes": 4096,    "dtype": 3,  "shape": [1024]},
        "w_gate": {"gguf": "ffn_gate.weight",     "convert": "mxfp8",        "bytes": 3145728, "dtype": 11, "shape": [3072, 1024]},
        "s_gate": {"gguf": "ffn_gate.weight",     "convert": "mxfp8_scales", "bytes": 98304,   "dtype": 1,  "shape": [3072, 32]},
        "w_up":   {"gguf": "ffn_up.weight",       "convert": "mxfp8",        "bytes": 3145728, "dtype": 11, "shape": [3072, 1024]},
        "s_up":   {"gguf": "ffn_up.weight",       "convert": "mxfp8_scales", "bytes": 98304,   "dtype": 1,  "shape": [3072, 32]},
        "w_down": {"gguf": "ffn_down.weight",     "convert": "mxfp8",        "bytes": 3145728, "dtype": 11, "shape": [1024, 3072]},
        "s_down": {"gguf": "ffn_down.weight",     "convert": "mxfp8_scales", "bytes": 98304,   "dtype": 1,  "shape": [1024, 96]},
    },
    "out": {
        "LM.norm": {"gguf": "output_norm.weight",             "convert": "tensor",       "bytes": 4096,      "dtype": 3,  "shape": [1024]},
        "LM.w_lm": {"gguf": "output.weight|token_embd.weight", "convert": "mxfp8",        "bytes": 155582464, "dtype": 11, "shape": [155582464]},
        "LM.s_lm": {"gguf": "output.weight|token_embd.weight", "convert": "mxfp8_scales", "bytes": 4861952,   "dtype": 1,  "shape": [4861952]},
    },
}


def main():
    man = {
        "format": 1,
        "model": "fun_asr_nano",
        "context": 4096,
        "cores": 4,
        "params": PARAMS,
        "kernels": {},
    }

    for role, fname in FILES.items():
        p = KDIR / fname
        assert p.is_file(), f"missing {p}"
        ins, outs = io_of(p)
        k = {"file": fname, "in": ins, "out": outs}
        if role == "decode":
            layout = p.with_suffix(".layout")
            assert layout.is_file(), f"missing {layout}"
            packs, members = mkmanifest.layout(str(layout))
            for mem in members:
                mem["kind"] = "out" if mem["name"].startswith("LM.") else "attn"
            k["packs"] = packs
            k["members"] = members
        man["kernels"][role] = k

    # Static contract assertions: all 40 k_b* decode inputs match prefill banks identically
    pre_in = {e["name"]: e for e in man["kernels"]["prefill"]["in"]}
    dec_in = {e["name"]: e for e in man["kernels"]["decode"]["in"]}
    banks = 0
    for name, e in dec_in.items():
        if name.startswith("k_b"):
            p = pre_in[name[2:]]
            assert (e["bytes"], e["shape"], e["dtype"]) == (p["bytes"], p["shape"], p["dtype"]), (name, e, p)
            banks += 1
    assert banks == 40, f"expected 40 shared banks, got {banks}"
    assert pre_in["b0_kv"]["bytes"] == dec_in["kv"]["bytes"], "prefill/decode KV size mismatch"

    out_path = KDIR / "manifest.json"
    out_path.write_text(json.dumps(man, indent=1) + "\n")

    lines = []
    for fname in sorted(list(FILES.values()) + ["manifest.json"]):
        h = hashlib.md5((KDIR / fname).read_bytes()).hexdigest()
        lines.append(f"{h}  {fname}")
    (KDIR / "kernels.md5").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B, {banks} shared banks verified) and kernels.md5")


if __name__ == "__main__":
    main()
