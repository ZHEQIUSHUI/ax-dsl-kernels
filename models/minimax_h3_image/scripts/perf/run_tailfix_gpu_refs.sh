#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
PY=/data/junda/h3img/venv/bin/python
pack64=$T/../h3lora/packs/block0_style_r64.npz
out=$T/ref_round6/exact
mkdir -p "$out" "$T/logs"

run_one() {
  local tier=$1 used=$2 kind=$3 source=$4 pack=${5:-}
  local output=$out/${tier}_block0_${kind}_u${used}.pt
  local log=$T/logs/gpu_tailfix_${tier}_${kind}_u${used}.log
  local args=(
    -u "$T/scripts/gpu_block_ref_prefix.py"
    --used "$used" --source "$source" --kind "tailfix_${tier}_${kind}_u${used}"
    --output "$output" --device cuda:1
  )
  if [[ -n "$pack" ]]; then
    args+=(--pack "$pack")
  fi
  nice -n 10 "$PY" "${args[@]}" > "$log" 2>&1
  echo "DONE tier=$tier kind=$kind used=$used"
}

source51=$T/ref_round4/4096_51/block0.pt
source300=$T/ref_round4/4096_300/block0.pt

run_one 5632 5206 base "$source51"
run_one 5632 5206 r64 "$source51" "$pack64"
run_one 5632 5600 base "$source51"
run_one 5632 5600 r64 "$source51" "$pack64"
run_one 16896 16663 base "$source300"
run_one 16896 16663 r64 "$source300" "$pack64"
