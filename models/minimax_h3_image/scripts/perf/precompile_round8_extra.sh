#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
R64=/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz
R128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz
nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py --npu npu \
  --out axmodels_round8/pre_r64_5632 --tiers 5632 --granule 512 --lora-pack "$R64" \
  --rank 64 --label pre_r64_5632 > logs/compile_round8_pre_r64_5632.log 2>&1 &
P1=$!
nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
  --out axmodels_round8/pre_r128_5632 --tiers 5632 --granule 512 --lora-pack "$R128" \
  --rank 128 --label pre_r128_5632 > logs/compile_round8_pre_r128_5632.log 2>&1 &
P2=$!
nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py --npu npu \
  --out axmodels_round8/pre_r64_10240 --tiers 10240 --granule 512 --lora-pack "$R64" \
  --rank 64 --label pre_r64_10240 > logs/compile_round8_pre_r64_10240.log 2>&1 &
P3=$!
wait $P1 $P2 $P3
echo PRECOMPILE_EXTRA_DONE
