#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
PYTHON=$T/npu/.venv/bin/python
pack64=$T/../h3lora/packs/block0_style_r64.npz
pack128=$T/../h3lora/packs/domokun_r96_block0.npz
GRANULE=256

used_for() {
  case "$1" in
    768) echo 767 ;;
    1280) echo 1279 ;;
    16640) echo 16639 ;;
    *) echo $(($1 - 1)) ;;
  esac
}

ref_for() {
  case "$1" in
    768) echo "$T/ref_round4/tiers/768" ;;
    1280) echo "$T/ref_round9/compile_1280" ;;
    4352) echo "$T/ref_round9/compile_4352" ;;
    16640) echo "$T/ref_round4/tiers/16640" ;;
    *) echo "$T/ref_round4/tiers/$1" ;;
  esac
}

run_base() {
  local tier=$1 used ref log out
  used=$(used_for "$tier"); ref=$(ref_for "$tier")
  log=$T/logs/round9_all_compile_base_${tier}.log
  out=$T/axmodels_round9/base_r${tier}
  (cd "$T/npu" && source script/npu_dev && \
    export PYTHONPATH=$T/scripts:$T/npu/sgl-kernel-axera/python:${PYTHONPATH:-} && \
    export PYTHONDONTWRITEBYTECODE=1 && \
    nice -n 10 "$PYTHON" -u "$T/scripts/compile_block_axmodel.py" \
      --size "$tier" --used "$used" --padded "$tier" --runtime-bounds \
      --runtime-granule "$GRANULE" \
      --ref-dir "$ref" --label "base_r${tier}" --out "$out") > "$log" 2>&1
  echo "DONE base $tier"
}

run_r64() {
  local tier=$1 used ref log out
  used=$(used_for "$tier"); ref=$(ref_for "$tier")
  log=$T/logs/round9_all_compile_r64_${tier}.log
  out=$T/axmodels_round9/lora_r${tier}
  (cd "$T/npu" && source script/npu_dev && \
    export PYTHONPATH=$T/scripts:$T/npu/sgl-kernel-axera/python:${PYTHONPATH:-} && \
    export PYTHONDONTWRITEBYTECODE=1 && \
    nice -n 10 "$PYTHON" -u "$T/scripts/compile_lora_axmodel.py" \
      --size "$tier" --used "$used" --padded "$tier" --runtime-granule "$GRANULE" \
      --ref-dir "$ref" --pack "$pack64" --label "lora_r${tier}" --out "$out") > "$log" 2>&1
  echo "DONE r64 $tier"
}

run_r128() {
  local tier=$1 used ref log out
  used=$(used_for "$tier"); ref=$(ref_for "$tier")
  log=$T/logs/round9_all_compile_r128_${tier}.log
  out=$T/axmodels_round9/lora_r${tier}_r128
  (cd "$T/npu" && source script/npu_dev && \
    export PYTHONPATH=$T/scripts:$T/npu-r128/sgl-kernel-axera/python:${PYTHONPATH:-} && \
    export PYTHONDONTWRITEBYTECODE=1 && \
    nice -n 10 "$PYTHON" -u "$T/scripts/compile_lora_axmodel.py" \
      --size "$tier" --used "$used" --padded "$tier" --runtime-granule "$GRANULE" \
      --ref-dir "$ref" --pack "$pack128" --label "lora_r${tier}_r128" --out "$out") > "$log" 2>&1
  echo "DONE r128 $tier"
}

export -f run_base run_r64 run_r128 used_for ref_for
export T PYTHON pack64 pack128 GRANULE

tiers="${TIERS:-768 1280}"
{
  for tier in $tiers; do echo "base $tier"; done
  for tier in $tiers; do echo "r64 $tier"; done
  for tier in $tiers; do echo "r128 $tier"; done
} | xargs -n 2 -P 3 bash -c 'set -e; kind=$0; tier=$1; "run_${kind}" "$tier"'
echo ROUND9_ALL_COMPILE_DONE
