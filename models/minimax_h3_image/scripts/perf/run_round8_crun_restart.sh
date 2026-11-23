#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
R64=/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz
R128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz
mkdir -p crun_out/round8_r64_2560 crun_out/round8_r64_10240 crun_out/round8_r64_12288 \
  crun_out/round8_r128_12288 crun_out/round8_r64_20480 crun_out/round8_r128_20480 \
  crun_out/round8_base_12288 crun_out/round8_zero_12288

nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_2560_fulltail/dit_internals.pt \
  --padded 2560 --granule 512 --axmodels axmodels_round8/r64_g512_a \
  --lora-pack "$R64" --mode lora --reference ref_round8/2560_block0_style_r64.pt \
  --base-reference ref_round8/2560_block0_style_r64.pt \
  --out logs/crun_round8_r64_2560.json --save-output crun_out/round8_r64_2560/output.pt \
  > logs/crun_round8_r64_2560.log 2>&1 &
P1=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_10240_fulltail/dit_internals.pt \
  --padded 10240 --granule 512 --axmodels axmodels_round8/pre_r64_10240 \
  --lora-pack "$R64" --mode lora --reference ref_round8/10240_block0_style_r64.pt \
  --base-reference ref_round8/10240_block0_style_r64.pt \
  --out logs/crun_round8_r64_10240.json --save-output crun_out/round8_r64_10240/output.pt \
  > logs/crun_round8_r64_10240.log 2>&1 &
P2=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_12288_fulltail/dit_internals.pt \
  --padded 12288 --granule 1024 --axmodels axmodels_round8/r64_g1024 \
  --lora-pack "$R64" --mode lora --reference ref_round8/12288_block0_style_r64.pt \
  --base-reference ref_round8/12288_block0_style_r64.pt \
  --out logs/crun_round8_r64_12288.json --save-output crun_out/round8_r64_12288/output.pt \
  > logs/crun_round8_r64_12288.log 2>&1 &
P3=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
  --internals ref_round7/r7_12288_fulltail/dit_internals.pt \
  --padded 12288 --granule 1024 --axmodels axmodels_round8/r128_g1024 \
  --lora-pack "$R128" --mode lora --reference ref_round8/12288_block0_domokun_r128.pt \
  --base-reference ref_round8/12288_block0_style_r64.pt \
  --out logs/crun_round8_r128_12288.json --save-output crun_out/round8_r128_12288/output.pt \
  > logs/crun_round8_r128_12288.log 2>&1 &
P4=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_20480_fulltail/dit_internals.pt \
  --padded 20480 --granule 1024 --axmodels axmodels_round8/pre_r64_20480 \
  --lora-pack "$R64" --mode lora --reference ref_round8/20480_block0_style_r64.pt \
  --base-reference ref_round8/20480_block0_style_r64.pt \
  --out logs/crun_round8_r64_20480.json --save-output crun_out/round8_r64_20480/output.pt \
  > logs/crun_round8_r64_20480.log 2>&1 &
P5=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
  --internals ref_round7/r7_20480_fulltail/dit_internals.pt \
  --padded 20480 --granule 1024 --axmodels axmodels_round8/pre_r128_20480 \
  --lora-pack "$R128" --mode lora --reference ref_round8/20480_block0_domokun_r128.pt \
  --base-reference ref_round8/20480_block0_style_r64.pt \
  --out logs/crun_round8_r128_20480.json --save-output crun_out/round8_r128_20480/output.pt \
  > logs/crun_round8_r128_20480.log 2>&1 &
P6=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_12288_fulltail/dit_internals.pt \
  --padded 12288 --granule 1024 --axmodels deliver_round7b --base-axmodels deliver_round7b \
  --lora-pack "$R64" --mode base --base-reference ref_round8/12288_block0_style_r64.pt \
  --out logs/crun_round8_base_12288.json --save-output crun_out/round8_base_12288/output.pt \
  > logs/crun_round8_base_12288.log 2>&1 &
P7=$!
nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_12288_fulltail/dit_internals.pt \
  --padded 12288 --granule 1024 --axmodels axmodels_round8/r64_g1024 \
  --lora-pack tmp/zero_r64.npz --mode lora --reference ref_round8/12288_block0_style_r64.pt \
  --base-reference ref_round8/12288_block0_style_r64.pt \
  --out logs/crun_round8_zero_12288.json --save-output crun_out/round8_zero_12288/output.pt \
  > logs/crun_round8_zero_12288.log 2>&1 &
P8=$!
wait $P1 $P2 $P3 $P4 $P5 $P6 $P7 $P8
echo RESTART_CRUN_DONE
