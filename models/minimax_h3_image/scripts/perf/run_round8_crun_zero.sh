#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
mkdir -p crun_out/round8_zero_5632 crun_out/round8_zero_12288
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round6/tailfix/5632/5632_block0.pt --used 5600 \
  --padded 5632 --granule 512 --axmodels axmodels_round8/pre_r64_5632 \
  --lora-pack tmp/zero_r64.npz --mode lora \
  --reference ref_round8/5632_block0_style_r64_u5600.pt \
  --base-reference ref_round8/5632_block0_base_u5600.pt \
  --out logs/crun_round8_zero_5632.json \
  --save-output crun_out/round8_zero_5632/output.pt \
  > logs/crun_round8_zero_5632.log 2>&1 &
P1=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_12288_fulltail/dit_internals.pt \
  --padded 12288 --granule 1024 --axmodels axmodels_round8/r64_g1024 \
  --lora-pack tmp/zero_r64.npz --mode lora \
  --reference ref_round8/12288_block0_style_r64.pt \
  --base-reference ref_round8/12288_block0_style_r64.pt \
  --out logs/crun_round8_zero_12288.json \
  --save-output crun_out/round8_zero_12288/output.pt \
  > logs/crun_round8_zero_12288.log 2>&1 &
P2=$!
wait $P1 $P2
echo ZERO_CRUN_DONE
