#!/bin/bash
set -u
T=/data/junda/work/qsmall/h3perf
cd "$T/npu"
source script/npu_dev
export PYTHONPATH=$T/scripts:$PWD/sgl-kernel-axera/python:${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1
export MINIMAX_H3_SIM_CYCLE_TRACE=0

run_base() {
  local size=$1 used=$2 label=$3 ref=$4
  nice -n 10 .venv/bin/python -u ../scripts/crun_dit_block.py \
    --size "$size" --used "$used" --padded "$size" \
    --ref-dir "../ref_round6/tailfix/$size" --reference "$ref" \
    --runtime-bounds --runtime-granule 1024 --label "$label" \
    > "../logs/crun_$label.log" 2>&1
}

run_r64() {
  local size=$1 used=$2 tag=$3 ref=$4
  nice -n 10 .venv/bin/python -u ../scripts/crun_dit_block_lora.py \
    --size "$size" --used "$used" --padded "$size" \
    --ref-dir "../ref_round6/tailfix/$size" \
    --lora-pack /data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz \
    --reference "$ref" --runtime-granule 1024 --tag "$tag" \
    > "../logs/crun_$tag.log" 2>&1
}

run_base 5632 5206 tailfixv2_base_5632_u5206 ../ref_round6/exact/5632_block0_base_u5206.pt &
P1=$!
run_base 5632 5600 tailfixv2_base_5632_u5600 ../ref_round6/exact/5632_block0_base_u5600.pt &
P2=$!
run_base 16896 16663 tailfixv2_base_16896_u16663 ../ref_round6/exact/16896_block0_base_u16663.pt &
P3=$!
run_r64 5632 5206 tailfixv2_r64_5632_u5206 ../ref_round6/exact/5632_block0_r64_u5206.pt &
P4=$!
run_r64 5632 5600 tailfixv2_r64_5632_u5600 ../ref_round6/exact/5632_block0_r64_u5600.pt &
P5=$!
run_r64 16896 16663 tailfixv2_r64_16896_u16663 ../ref_round6/exact/16896_block0_r64_u16663.pt &
P6=$!
wait $P1 $P2 $P3 $P4 $P5 $P6
echo ALLDONE
