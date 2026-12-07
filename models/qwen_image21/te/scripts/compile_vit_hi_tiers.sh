#!/usr/bin/env bash
set -eo pipefail
export PYTHONPATH="${PYTHONPATH:-}"
source /data/junda/work/qsmall/redesign/up_env.sh
cd /data2/qsmall/qimg21/te

for TIER in 9728 16896; do
  echo "=== [$(date '+%H:%M:%S')] Compiling vit_block N=${TIER} ==="
  VIT_N=${TIER} python3 -u - <<'PY'
import os, shutil, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "/data2/qsmall/qimg21/te/scripts")
import axnn.dsl as ax
import vit_kernels_bf16 as K
from eval_vit_crun import load_visual_weights, block_weight_dict, build_kmask

N = K.N
out_dir = Path("/data2/qsmall/qimg21/te/output/crun_vit_edit1024/axmodels")
cache_dir = Path("/data2/qsmall/qimg21/te/output/vit_modular_cache")
dump_dir = Path(f"/data2/qsmall/qimg21/te/output/crun_vit_edit1024/artifacts_n{N}")
out_dir.mkdir(parents=True, exist_ok=True)
cache_dir.mkdir(parents=True, exist_ok=True)
dump_dir.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(8)
ax.init(chip_num=1, core_num=K.CORES)
sd = load_visual_weights(Path("/data/junda/models/Qwen-Image-2.1/text_encoder"))
kmask, nblk = build_kmask(N, N)
ker = ax.builder(K.vit_block, run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=cache_dir, dump_path=dump_dir)
t0 = time.time()
p = Path(ker[4, 4].compile(
    x_in=torch.zeros((N, K.H), dtype=torch.bfloat16),
    cos=torch.zeros((N, K.HD // 2), dtype=torch.bfloat16),
    sin=torch.zeros((N, K.HD // 2), dtype=torch.bfloat16),
    kmask=kmask,
    nblk=nblk,
    **block_weight_dict(sd, 0),
    x_out=torch.empty((N, K.H), dtype=torch.bfloat16),
))
dt = time.time() - t0
dst = out_dir / f"qwen3vl8b_vit_block{N}_bf16.axmodel"
shutil.copyfile(p, dst)
print(f"COMPILED vit_block N={N}: {dt:.1f}s -> {dst.name} ({dst.stat().st_size} B = {dst.stat().st_size/1024:.1f} KB)", flush=True)
PY
done
echo "=== [$(date '+%H:%M:%S')] ALL HI TIERS DONE ==="
