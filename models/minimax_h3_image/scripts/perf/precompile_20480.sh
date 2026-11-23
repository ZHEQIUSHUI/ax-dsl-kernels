#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py \
  --npu npu --out axmodels_round8/pre_r64_20480 --tiers 20480 --granule 1024 \
  --lora-pack /data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz \
  --rank 64 --label pre_r64_20480 > logs/compile_round8_pre_r64_20480.log 2>&1 &
P1=$!
nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py \
  --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
  --out axmodels_round8/pre_r128_20480 --tiers 20480 --granule 1024 \
  --lora-pack /data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz \
  --rank 128 --label pre_r128_20480 > logs/compile_round8_pre_r128_20480.log 2>&1 &
P2=$!
wait $P1 $P2
echo PRECOMPILE_20480_DONE
