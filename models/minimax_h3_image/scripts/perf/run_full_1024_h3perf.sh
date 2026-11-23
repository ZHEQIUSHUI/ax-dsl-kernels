#!/bin/sh
# Re-run the published 1024 image flow with the h3perf kernel worktree.
set -eu

ROOT=/mnt/ssd/qiushui/h3perf
BOARD_PKG=/root/h3img/board_pkg
OUT=${OUT:-$ROOT/output/t2i_1024_h3perf}

mkdir -p "$ROOT/output" "$ROOT/logs"
export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export AXCL_DEVICE_ID=0
export PYTHONPATH="$ROOT/npu/axnn:$ROOT/npu/sgl-kernel-axera/python:$ROOT/scripts:$BOARD_PKG/runner"

exec /root/h3img/venv/bin/python "$ROOT/scripts/run_t2i_npu.py" \
    --run-mode brun \
    --inputs "$BOARD_PKG/inputs/t2i_1024.pt" \
    --size 1024 \
    --steps 6 \
    --blocks 50 \
    --cache "$BOARD_PKG/axmodels_board_v3" \
    --payload /root/h3img/payload \
    --vae-weights /root/h3img/payload/vae_bf16.safetensors \
    --save-latents \
    --verbose \
    --out "$OUT.png" \
    --metrics "$OUT.json"
