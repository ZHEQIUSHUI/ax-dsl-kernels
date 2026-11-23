#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
PY=/data/junda/h3img/venv/bin/python
pack64=$T/../h3lora/packs/block0_style_r64.npz
pack128=$T/../h3lora/packs/domokun_r96_block0.npz
source_ref=$T/ref_round4/4096_51/block0.pt
out=$T/ref_round6/exact
mkdir -p "$out" "$T/logs"

run_one() {
  local tier=$1 used=$2 kind=$3 device=$4 pack=${5:-}
  local output=$out/${tier}_block0_${kind}.pt
  local log=$T/logs/gpu_round6_${tier}_${kind}_u${used}.log
  local args=(
    -u "$T/scripts/gpu_block_ref_prefix.py"
    --used "$used" --source "$source_ref" --kind "${tier}_${kind}"
    --output "$output" --device "$device"
  )
  if [[ -n "$pack" ]]; then
    args+=(--pack "$pack")
  fi
  nice -n 10 "$PY" "${args[@]}" > "$log" 2>&1
  echo "DONE tier=$tier kind=$kind used=$used device=$device"
}

gpu0() {
  run_one 5632 4732 base cuda:0
  run_one 5632 4732 r64 cuda:0 "$pack64"
  run_one 5632 4732 r128 cuda:0 "$pack128"
  run_one 12800 11900 base cuda:0
  run_one 12800 11900 r64 cuda:0 "$pack64"
  run_one 12800 11900 r128 cuda:0 "$pack128"
  run_one 4608 4353 r64 cuda:0 "$pack64"
  run_one 4608 4353 r128 cuda:0 "$pack128"
}

gpu1() {
  run_one 8704 8091 base cuda:1
  run_one 8704 8091 r64 cuda:1 "$pack64"
  run_one 8704 8091 r128 cuda:1 "$pack128"
  run_one 16896 15996 base cuda:1
  run_one 16896 15996 r64 cuda:1 "$pack64"
  run_one 16896 15996 r128 cuda:1 "$pack128"
  run_one 1536 1281 r64 cuda:1 "$pack64"
  run_one 1536 1281 r128 cuda:1 "$pack128"
}

status=0
gpu0 & pid0=$!
gpu1 & pid1=$!
wait "$pid0" || status=$?
wait "$pid1" || status=$?
exit "$status"
