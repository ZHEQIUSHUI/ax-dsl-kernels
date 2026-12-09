"""Build and/or PYRUN-check the MOSS-TD 4-core fused Whisper+VQAdaptor audio encoder kernel."""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
HF_DEFAULT = Path("/data/junda/hf/MOSS-Transcribe-Diarize")
DUMP_DEFAULT = Path("/data/junda/work/qsmall/moss/ref/dump_test2_17s.npz")


def random_weights(layers: int = 24):
    from moss_audio_kernel import H, F as FFN, OUT, P, MEL_BINS
    torch.manual_seed(0)
    def rnd(*sh, sc=0.02):
        return (torch.randn(*sh) * sc).to(torch.bfloat16).contiguous()
    return {
        "w_c1": rnd(H, 256), "b_c1": rnd(H),
        "w_c2": rnd(H, 3 * H), "b_c2": rnd(H),
        "pos_emb": rnd(P, H),
        "ln1w": rnd(layers, H) + 1.0, "ln1b": rnd(layers, H),
        "qkvw": rnd(layers, 3 * H, H), "qkvb": rnd(layers, 3 * H),
        "ow": rnd(layers, H, H), "ob": rnd(layers, H),
        "ln2w": rnd(layers, H) + 1.0, "ln2b": rnd(layers, H),
        "upw": rnd(layers, FFN, H), "upb": rnd(layers, FFN),
        "downw": rnd(layers, H, FFN), "downb": rnd(layers, H),
        "postw": rnd(H) + 1.0, "postb": rnd(H),
        "p1w": rnd(OUT, 4 * H), "p1b": rnd(OUT),
        "p2w": rnd(OUT, OUT), "p2b": rnd(OUT),
        "pnormw": rnd(OUT) + 1.0, "pnormb": rnd(OUT),
    }


def run_one(cache_dir: str, layers: int):
    import axnn.dsl as ax
    from moss_audio_kernel import ABI, CORES, MEL_FRAMES, MEL_BINS, OUT_P, OUT, build_kernel, make_scratch

    os.makedirs(cache_dir, exist_ok=True)
    ax.init(chip_num=1, core_num=CORES)
    kernel, _ = build_kernel(layers=layers, run_mode="CRUN", cache_path=cache_dir, dump_path=cache_dir)
    args = {
        "mel": torch.zeros((MEL_FRAMES, MEL_BINS), dtype=torch.bfloat16),
        "out": torch.zeros((OUT_P, OUT), dtype=torch.float32),
        **random_weights(layers),
        **make_scratch(),
    }
    print(f"[audio-one] compiling layers={layers}...", flush=True)
    kernel[CORES](*[args[k] for k in ABI])
    print("[audio-one] done", flush=True)


def run_check(layers: int, hf_dir: Path, dump_path: Path):
    import axnn.dsl as ax
    from safetensors.torch import load_file
    from moss_audio_kernel import ABI, CORES, OUT_P, OUT, build_kernel, make_scratch, prepare_weights

    ax.init(chip_num=1, core_num=CORES)
    dump = np.load(dump_path)
    mel_c = torch.from_numpy(dump["input_features"][0])  # [80, 3000]
    mel_t = mel_c.transpose(0, 1).to(torch.bfloat16).contiguous()  # [3000, 80]

    w = prepare_weights(hf_dir, layers=layers)
    out = torch.zeros((OUT_P, OUT), dtype=torch.float32)
    args = {"mel": mel_t, "out": out, **w, **make_scratch()}
    kernel, _ = build_kernel(layers=layers, run_mode="PYRUN", cache_path=f"/tmp/moss_audio_pyrun_l{layers}")
    t0 = time.time()
    kernel[CORES](*[args[k] for k in ABI])
    print(f"[audio-check] PYRUN layers={layers} done in {time.time() - t0:.1f}s", flush=True)

    # PyTorch reference for same `layers` layers
    sd = {}
    for p in sorted(glob.glob(str(hf_dir / "*.safetensors"))):
        sd.update(load_file(p))
    x = mel_c.unsqueeze(0).to(torch.bfloat16)
    x = F.gelu(F.conv1d(x, sd["model.whisper_encoder.conv1.weight"].bfloat16(),
                        sd["model.whisper_encoder.conv1.bias"].bfloat16(), stride=1, padding=1))
    x = F.gelu(F.conv1d(x, sd["model.whisper_encoder.conv2.weight"].bfloat16(),
                        sd["model.whisper_encoder.conv2.bias"].bfloat16(), stride=2, padding=1))
    x = x.transpose(1, 2) + sd["model.whisper_encoder.embed_positions.weight"].bfloat16().unsqueeze(0)
    for l in range(layers):
        p = f"model.whisper_encoder.layers.{l}."
        h = F.layer_norm(x.float(), (1024,), sd[p + "self_attn_layer_norm.weight"].float(),
                         sd[p + "self_attn_layer_norm.bias"].float(), 1e-5).bfloat16()
        q = F.linear(h, sd[p + "self_attn.q_proj.weight"].bfloat16(), sd[p + "self_attn.q_proj.bias"].bfloat16())
        k = F.linear(h, sd[p + "self_attn.k_proj.weight"].bfloat16(), None)
        v = F.linear(h, sd[p + "self_attn.v_proj.weight"].bfloat16(), sd[p + "self_attn.v_proj.bias"].bfloat16())
        q = q.view(1, 1500, 16, 64).transpose(1, 2).float()
        k = k.view(1, 1500, 16, 64).transpose(1, 2).float()
        v = v.view(1, 1500, 16, 64).transpose(1, 2).float()
        att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 1500, 1024).bfloat16()
        a = F.linear(att, sd[p + "self_attn.out_proj.weight"].bfloat16(), sd[p + "self_attn.out_proj.bias"].bfloat16())
        x1 = (x.float() + a.float()).bfloat16()
        h2 = F.layer_norm(x1.float(), (1024,), sd[p + "final_layer_norm.weight"].float(),
                          sd[p + "final_layer_norm.bias"].float(), 1e-5).bfloat16()
        u = F.gelu(F.linear(h2, sd[p + "fc1.weight"].bfloat16(), sd[p + "fc1.bias"].bfloat16()).float()).bfloat16()
        d = F.linear(u, sd[p + "fc2.weight"].bfloat16(), sd[p + "fc2.bias"].bfloat16())
        x = (x1.float() + d.float()).bfloat16()
    wh = F.layer_norm(x.float(), (1024,), sd["model.whisper_encoder.layer_norm.weight"].float(),
                      sd["model.whisper_encoder.layer_norm.bias"].float(), 1e-5)
    m = wh.bfloat16().reshape(1, 375, 4096)
    u = F.silu(F.linear(m, sd["model.vq_adaptor.layers.0.weight"].bfloat16(),
                        sd["model.vq_adaptor.layers.0.bias"].bfloat16()).float()).bfloat16()
    y = F.linear(u, sd["model.vq_adaptor.layers.2.weight"].bfloat16(),
                 sd["model.vq_adaptor.layers.2.bias"].bfloat16())
    ref = F.layer_norm(y.float(), (1024,), sd["model.vq_adaptor.layers.3.weight"].float(),
                       sd["model.vq_adaptor.layers.3.bias"].float(), 1e-6)[0]  # [375, 1024]

    got = out[:375]
    c_all = F.cosine_similarity(got, ref, dim=-1)
    n_tok = dump["adaptor_out"].shape[0]
    c_valid = F.cosine_similarity(got[:n_tok], ref[:n_tok], dim=-1)
    print(f"AUDIO CHECK L={layers}: all375 cos mean={c_all.mean():.6f} min={c_all.min():.6f} | valid{n_tok} cos mean={c_valid.mean():.6f} min={c_valid.min():.6f}", flush=True)
    assert c_valid.min().item() > 0.999, f"cos too low: {c_valid.min().item()}"
    print("AUDIO CHECK PASS!", flush=True)


def compile_and_stop(out_dir: Path, layers: int, name: str):
    cache_dir = out_dir / "cache_audio"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"build_{name}.log"
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--one", "--cache", str(cache_dir), "--layers", str(layers)]
    print(f"[build] compiling {name} (L={layers}) -> {cache_dir}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
        found, last, stable_since = None, None, None
        try:
            while time.time() - t0 < 3600:
                hits = glob.glob(str(cache_dir / "*.compiled.axmodel"))
                if hits:
                    path = max(hits, key=os.path.getmtime)
                    sz = os.path.getsize(path)
                    if sz == last and sz > 0:
                        if stable_since is None:
                            stable_since = time.time()
                        elif time.time() - stable_since > 2.0:
                            found = path
                            break
                    else:
                        last, stable_since = sz, None
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if found is None:
            tail = log_path.read_text()[-2000:]
            raise SystemExit(f"[build] FAILED for {name}:\n{tail}")
    dst = out_dir / f"{name}.axmodel"
    shutil.copy(found, dst)
    print(f"[build] wrote {dst} ({dst.stat().st_size} bytes) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=str(HERE.parent / "kernels"))
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--name", default="moss_td_audio_enc_bf16_npu4")
    ap.add_argument("--hf", default=str(HF_DEFAULT))
    ap.add_argument("--dump", default=str(DUMP_DEFAULT))
    args = ap.parse_args()
    if args.one:
        run_one(args.cache, args.layers)
    elif args.check:
        run_check(args.layers, Path(args.hf), Path(args.dump))
    else:
        out_dir = Path(args.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        compile_and_stop(out_dir, args.layers, args.name)


if __name__ == "__main__":
    main()
