#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
R64=/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz
R128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz
mkdir -p crun_out/round8_base_5632 crun_out/round8_base_12288

lora_r64() {
  local tier=$1 granule=$2 ax=$3 internals=$4 ref=$5 baseref=$6 used=${7:-}
  local extra=()
  [[ -n $used ]] && extra+=(--used "$used")
  nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
    --npu npu --internals "$internals" --padded "$tier" --granule "$granule" \
    --axmodels "$ax" --lora-pack "$R64" --mode lora \
    --reference "$ref" --base-reference "$baseref" "${extra[@]}" \
    --out "logs/crun_round8_r64_${tier}.json" \
    --save-output "crun_out/round8_r64_${tier}/output.pt" \
    > "logs/crun_round8_r64_${tier}.log" 2>&1
}
lora_r128() {
  local tier=$1 granule=$2 ax=$3 internals=$4 ref=$5 baseref=$6 used=${7:-}
  local extra=()
  [[ -n $used ]] && extra+=(--used "$used")
  nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
    --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
    --internals "$internals" --padded "$tier" --granule "$granule" \
    --axmodels "$ax" --lora-pack "$R128" --mode lora \
    --reference "$ref" --base-reference "$baseref" "${extra[@]}" \
    --out "logs/crun_round8_r128_${tier}.json" \
    --save-output "crun_out/round8_r128_${tier}/output.pt" \
    > "logs/crun_round8_r128_${tier}.log" 2>&1
}
base() {
  local tier=$1 granule=$2 ax=$3 internals=$4 baseref=$5 used=${6:-}
  local extra=()
  [[ -n $used ]] && extra+=(--used "$used")
  nice -n 10 "$PY" -u scripts/crun_round8_edit_lora.py \
    --npu npu --internals "$internals" --padded "$tier" --granule "$granule" \
    --axmodels "$ax" --base-axmodels "$ax" --lora-pack "$R64" --mode base \
    --base-reference "$baseref" "${extra[@]}" \
    --out "logs/crun_round8_base_${tier}.json" \
    --save-output "crun_out/round8_base_${tier}/output.pt" \
    > "logs/crun_round8_base_${tier}.log" 2>&1
}

mkdir -p crun_out/round8_r64_5632 crun_out/round8_r128_5632 crun_out/round8_r64_10240 \
  crun_out/round8_r64_12288 crun_out/round8_r128_12288 crun_out/round8_r64_20480 \
  crun_out/round8_r128_20480

lora_r64 5632 512 axmodels_round8/pre_r64_5632 ref_round6/tailfix/5632/5632_block0.pt \
  ref_round8/5632_block0_style_r64_u5600.pt ref_round8/5632_block0_base_u5600.pt 5600 &
P1=$!
lora_r128 5632 512 axmodels_round8/pre_r128_5632 ref_round6/tailfix/5632/5632_block0.pt \
  ref_round8/5632_block0_domokun_r128_u5600.pt ref_round8/5632_block0_base_u5600.pt 5600 &
P2=$!
lora_r64 10240 512 axmodels_round8/pre_r64_10240 ref_round7/r7_10240_fulltail/dit_internals.pt \
  ref_round8/10240_block0_style_r64.pt ref_round8/10240_block0_style_r64.pt &
P3=$!
lora_r64 12288 1024 axmodels_round8/r64_g1024 ref_round7/r7_12288_fulltail/dit_internals.pt \
  ref_round8/12288_block0_style_r64.pt ref_round8/12288_block0_style_r64.pt &
P4=$!
lora_r128 12288 1024 axmodels_round8/r128_g1024 ref_round7/r7_12288_fulltail/dit_internals.pt \
  ref_round8/12288_block0_domokun_r128.pt ref_round8/12288_block0_style_r64.pt &
P5=$!
lora_r64 20480 1024 axmodels_round8/pre_r64_20480 ref_round7/r7_20480_fulltail/dit_internals.pt \
  ref_round8/20480_block0_style_r64.pt ref_round8/20480_block0_style_r64.pt &
P6=$!
lora_r128 20480 1024 axmodels_round8/pre_r128_20480 ref_round7/r7_20480_fulltail/dit_internals.pt \
  ref_round8/20480_block0_domokun_r128.pt ref_round8/20480_block0_style_r64.pt &
P7=$!
base 5632 512 deliver_round7 ref_round6/tailfix/5632/5632_block0.pt \
  ref_round8/5632_block0_base_u5600.pt 5600 &
P8=$!
base 12288 1024 deliver_round7b ref_round7/r7_12288_fulltail/dit_internals.pt \
  ref_round8/12288_block0_style_r64.pt &
P9=$!
wait $P1 $P2 $P3 $P4 $P5 $P6 $P7 $P8 $P9
echo MAIN_CRUN_DONE
