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
  echo "START $tag pid=?"
  nice -n 10 "$@" > "$T/logs/crun_${tag}.log" 2>&1 &
  local pid=$!
  PIDS+=("$pid")
  TAGS+=("$tag")
  echo "START $tag pid=$pid"
}

lora() {
  local tag=$1 size=$2 used=$3 padded=$4 refdir=$5 pack=$6 reference=$7 pyenv=$8
  if [ "$pyenv" = r128 ]; then
    spawn "$tag" env PYTHONPATH="$SGL128:$PYTHONPATH" "$PY" -u \
      "$T/scripts/crun_dit_block_lora.py" --size "$size" --used "$used" \
      --padded "$padded" --ref-dir "$refdir" --lora-pack "$pack" \
      --reference "$reference" --tag "$tag"
  else
    spawn "$tag" "$PY" -u "$T/scripts/crun_dit_block_lora.py" --size "$size" \
      --used "$used" --padded "$padded" --ref-dir "$refdir" --lora-pack "$pack" \
      --reference "$reference" --tag "$tag"
  fi
}

base() {
  local tag=$1 size=$2 used=$3 padded=$4 refdir=$5
  spawn "$tag" "$PY" -u "$T/scripts/crun_dit_block.py" --size "$size" \
    --used "$used" --padded "$padded" --ref-dir "$refdir" --runtime-bounds \
    --label "$tag"
}

final() {
  local tag=$1 size=$2 used=$3 padded=$4 refdir=$5
  spawn "$tag" "$PY" -u "$T/scripts/crun_final_tier.py" --size "$size" \
    --used "$used" --padded "$padded" --ref-dir "$refdir" --tag "$tag"
}

lora round4_lora_r64_768 512 556 768 "$T/ref_round4/512_300" \
  "$T/../h3lora/packs/block0_style_r64.npz" \
  "$T/ref_round4/512_300/512_block0_style_r64.pt" r64
lora round4_lora_r128_768 512 556 768 "$T/ref_round4/512_300" \
  "$T/../h3lora/packs/domokun_r96_block0.npz" \
  "$T/ref_round4/512_300/512_block0_domokun_r128.pt" r128

for spec in "2048 2000" "3072 3000" "4096 4000"; do
  set -- $spec
  padded=$1
  used=$2
  ref=$T/ref_round4/tiers/$padded
  base "round4_base_${padded}" "$padded" "$used" "$padded" "$ref"
  final "round4_final_${padded}" "$padded" "$used" "$padded" "$ref"
  lora "round4_lora_r64_${padded}" "$padded" "$used" "$padded" "$ref" \
    "$T/../h3lora/packs/block0_style_r64.npz" \
    "$ref/${padded}_block0_style_r64.pt" r64
  lora "round4_lora_r128_${padded}" "$padded" "$used" "$padded" "$ref" \
    "$T/../h3lora/packs/domokun_r96_block0.npz" \
    "$ref/${padded}_block0_domokun_r128.pt" r128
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
