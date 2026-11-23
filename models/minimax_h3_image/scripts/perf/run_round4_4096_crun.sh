#!/bin/bash
set -u

T=/data/junda/work/qsmall/h3perf
cd "$T/npu"
source script/npu_dev
export PYTHONPATH=$T/scripts:$PWD/sgl-kernel-axera/python:${PYTHONPATH:-}
PY=$T/npu/.venv/bin/python
REF=$T/ref_round4/tiers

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
  spawn "round4_base_${padded}" "$PY" -u "$T/scripts/crun_dit_block.py" \
    --size "$padded" --used "$used" --padded "$padded" --ref-dir "$REF/$padded" \
    --runtime-bounds --label "round4_base_${padded}"
  spawn "round4_final_${padded}" "$PY" -u "$T/scripts/crun_final_tier.py" \
    --size "$padded" --used "$used" --padded "$padded" --ref-dir "$REF/$padded" \
    --tag "round4_final_${padded}"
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
