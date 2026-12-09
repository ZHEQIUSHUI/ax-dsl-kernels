#!/usr/bin/env python3
"""Generate manifest.json and kernels.md5 for MOSS-Transcribe-Diarize (4-core AX8860)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/data/junda/work/ax-dsl-kernels/tools/manifest")
import onnx  # noqa: E402
import mkmanifest  # noqa: E402
from onnx_io import entry  # noqa: E402

HERE = Path(__file__).resolve().parent
KDIR = HERE / "kernels"

FILES = {
    "audio.enc": "moss_td_audio_enc_bf16_npu4.axmodel",
    "prefill": "moss_td_prefill256_mx8_c16384_npu4.axmodel",
    "decode": "moss_td_decode_g28_mx8_lm8_c16384_npu4.axmodel",
}


def io_of(path: Path):
    m = onnx.load(str(path), load_external_data=False)
    return (
        mkmanifest.io_entries([entry(v) for v in m.graph.input]),
        mkmanifest.io_entries([entry(v) for v in m.graph.output]),
    )


def main():
    ref = json.loads(Path("/data/junda/work/ax-dsl-kernels/models/qwen3_asr/qwen3_asr_0.6b.manifest.json").read_text())
    man = {
        "format": 1,
        "model": "moss_td",
        "context": 16384,
        "cores": 4,
        "params": ref["params"],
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

    # Static contract check: all 40 k_b* decode inputs match prefill banks identically
    pre_in = {e["name"]: e for e in man["kernels"]["prefill"]["in"]}
    dec_in = {e["name"]: e for e in man["kernels"]["decode"]["in"]}
    banks = 0
    for name, e in dec_in.items():
        if name.startswith("k_b"):
            p = pre_in[name[2:]]
            assert (e["bytes"], e["shape"], e["dtype"]) == (p["bytes"], p["shape"], p["dtype"]), (name, e, p)
            banks += 1
    assert banks == 40, banks
    assert pre_in["b0_kv"]["bytes"] == dec_in["kv"]["bytes"]

    out_path = KDIR / "manifest.json"
    out_path.write_text(json.dumps(man, indent=1) + "\n")

    # kernels.md5
    lines = []
    for fname in sorted(list(FILES.values()) + ["manifest.json"]):
        h = hashlib.md5((KDIR / fname).read_bytes()).hexdigest()
        lines.append(f"{h}  {fname}")
    (KDIR / "kernels.md5").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B, {banks} shared banks verified) and kernels.md5")


if __name__ == "__main__":
    main()
