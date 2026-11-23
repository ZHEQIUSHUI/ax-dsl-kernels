#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
R64=/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz
R128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz
mkdir -p crun_out/round8_r64_5632 crun_out/round8_r128_5632 \
  crun_out/round8_base_5632 crun_out/round8_zero_5632
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_10240_fulltail/dit_internals.pt --used 5600 \
  --padded 5632 --granule 512 --axmodels axmodels_round8/pre_r64_5632 \
  --lora-pack "$R64" --mode lora \
  --reference ref_round8/5632_block0_style_r64_u5600_edit.pt \
  --base-reference ref_round8/5632_block0_style_r64_u5600_edit.pt \
  --out logs/crun_round8_r64_5632.json --save-output crun_out/round8_r64_5632/output.pt \
  > logs/crun_round8_r64_5632.log 2>&1 &
P1=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
  --internals ref_round7/r7_10240_fulltail/dit_internals.pt --used 5600 \
  --padded 5632 --granule 512 --axmodels axmodels_round8/pre_r128_5632 \
  --lora-pack "$R128" --mode lora \
  --reference ref_round8/5632_block0_domokun_r128_u5600_edit.pt \
  --base-reference ref_round8/5632_block0_style_r64_u5600_edit.pt \
  --out logs/crun_round8_r128_5632.json --save-output crun_out/round8_r128_5632/output.pt \
  > logs/crun_round8_r128_5632.log 2>&1 &
P2=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_10240_fulltail/dit_internals.pt --used 5600 \
  --padded 5632 --granule 512 --axmodels deliver_round7 --base-axmodels deliver_round7 \
  --lora-pack "$R64" --mode base \
  --base-reference ref_round8/5632_block0_style_r64_u5600_edit.pt \
  --out logs/crun_round8_base_5632.json --save-output crun_out/round8_base_5632/output.pt \
  > logs/crun_round8_base_5632.log 2>&1 &
P3=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_10240_fulltail/dit_internals.pt --used 5600 \
  --padded 5632 --granule 512 --axmodels axmodels_round8/pre_r64_5632 \
  --lora-pack tmp/zero_r64.npz --mode lora \
  --reference ref_round8/5632_block0_style_r64_u5600_edit.pt \
  --base-reference ref_round8/5632_block0_style_r64_u5600_edit.pt \
  --out logs/crun_round8_zero_5632.json --save-output crun_out/round8_zero_5632/output.pt \
  > logs/crun_round8_zero_5632.log 2>&1 &
P4=$!
wait $P1 $P2 $P3 $P4
echo CRUN_5632_EDIT_DONE
