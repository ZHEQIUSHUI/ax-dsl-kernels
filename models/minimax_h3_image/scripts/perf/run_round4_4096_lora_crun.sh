#!/bin/bash
set -u

T=/data/junda/work/qsmall/h3perf
cd "$T/npu"
source script/npu_dev
export PYTHONPATH=$T/scripts:$PWD/sgl-kernel-axera/python:${PYTHONPATH:-}
PY=$T/npu/.venv/bin/python
SGL128=$T/npu-r128/sgl-kernel-axera/python

declare -a PIDS=()
declare -a TAGS=()

spawn() {
  local tag=$1
  shift
  nice -n 10 "$@" > "$T/logs/crun_${tag}.log" 2>&1 &
  PIDS+=("$!")
  TAGS+=("$tag")
  echo "START $tag pid=$!"
}

for spec in "16640 16435" "16896 16684"; do
  set -- $spec
  padded=$1
  used=$2
  ref=$T/ref_round4/tiers/$padded
  spawn "round4_lora_r64_${padded}" "$PY" -u "$T/scripts/crun_dit_block_lora.py" \
    --size "$padded" --used "$used" --padded "$padded" --ref-dir "$ref" \
    --lora-pack "$T/../h3lora/packs/block0_style_r64.npz" \
    --reference "$ref/${padded}_block0_style_r64.pt" --tag "round4_lora_r64_${padded}"
  spawn "round4_lora_r128_${padded}" env PYTHONPATH="$SGL128:$PYTHONPATH" "$PY" -u \
    "$T/scripts/crun_dit_block_lora.py" --size "$padded" --used "$used" \
    --padded "$padded" --ref-dir "$ref" \
    --lora-pack "$T/../h3lora/packs/domokun_r96_block0.npz" \
    --reference "$ref/${padded}_block0_domokun_r128.pt" --tag "round4_lora_r128_${padded}"
done

status=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "DONE ${TAGS[$i]}"
  else
    rc=$?
    echo "FAIL ${TAGS[$i]} rc=$rc log=$T/logs/crun_${TAGS[$i]}.log"
    status=$rc
  fi
done
exit "$status"
