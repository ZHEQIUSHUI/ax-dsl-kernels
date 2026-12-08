#!/bin/bash
set -u
T=/data/junda/work/qsmall/h3perf
cd "$T/npu"
source script/npu_dev
export PYTHONPATH=$T/scripts:$PWD/sgl-kernel-axera/python:${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1
export MINIMAX_H3_SIM_CYCLE_TRACE=0
export MINIMAX_H3_RUNTIME_GRANULE=1024

run_tier() {
  local padded=$1 used=$2 tail=$3
  nice -n 10 .venv/bin/python -u ../scripts/crun_round7_edit.py \
    --internals "../ref_round7/r7_${padded}_fulltail/dit_internals.pt" \
    --padded "$padded" --axmodels ../axmodels_round7/sevenb_fixed \
    --variant block,final --tail-start "$tail" \
    --out "../logs/crun_round7b_${padded}.json" \
    > "../logs/crun_round7b_${padded}.log" 2>&1
}

run_tier 12288 12228 11264 &
P1=$!
run_tier 18432 18320 17408 &
P2=$!
run_tier 20480 20384 19456 &
P3=$!
wait $P1 $P2 $P3
echo ALLDONE
