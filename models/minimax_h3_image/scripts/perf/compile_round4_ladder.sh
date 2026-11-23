#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
kind=${1:?usage: compile_round4_ladder.sh base|final|r64|r128 [tiers]}
tiers=${2:-"512 768 1024 1792 2048 2304 2560 2816 3072 3328 3584 3840 4096"}
pack64=$T/../h3lora/packs/block0_style_r64.npz
pack128=$T/../h3lora/packs/domokun_r96_block0.npz

case "$kind" in
  r128)
    worktree=$T/npu
    kernel_path=$T/npu-r128/sgl-kernel-axera/python
    ;;
  base|final|r64)
    worktree=$T/npu
    kernel_path=$T/npu/sgl-kernel-axera/python
    ;;
  *) echo "unknown kind: $kind" >&2; exit 2 ;;
esac
cd "$worktree"
source script/npu_dev
export PYTHONPATH=$T/scripts:$kernel_path:${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1
PY=$T/npu/.venv/bin/python

used_for() {
  case "$1" in
    512) echo 307 ;;
    768) echo 556 ;;
    1024) echo 1024 ;;
    1792) echo 1792 ;;
    2048) echo 2000 ;;
    2304) echo 2304 ;;
    2560) echo 2560 ;;
    2816) echo 2816 ;;
    3072) echo 3000 ;;
    3328) echo 3328 ;;
    3584) echo 3584 ;;
    3840) echo 3840 ;;
    4096) echo 4000 ;;
    16640) echo 16435 ;;
    16896) echo 16684 ;;
    *) echo 1075 ;;
  esac
}

for padded in $tiers; do
  used=$(used_for "$padded")
  ref=$T/ref_round4/tiers/$padded
  log=$T/logs/compile_round4_${kind}_${padded}.log
  case "$kind" in
    base)
      out=$T/axmodels_round4/base_r${padded}
      nice -n 10 "$PY" -u "$T/scripts/compile_block_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" --runtime-bounds \
        --ref-dir "$ref" --label "base_r${padded}" --out "$out" > "$log" 2>&1
      ;;
    final)
      out=$T/axmodels_round4/final_r${padded}
      nice -n 10 "$PY" -u "$T/scripts/compile_final_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" \
        --ref-dir "$ref" --label "final_r${padded}" --out "$out" > "$log" 2>&1
      ;;
    r64)
      out=$T/axmodels_round4/lora_r${padded}
      nice -n 10 "$PY" -u "$T/scripts/compile_lora_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" \
        --ref-dir "$ref" --pack "$pack64" --label "lora_r${padded}" --out "$out" > "$log" 2>&1
      ;;
    r128)
      out=$T/axmodels_round4/lora_r${padded}_r128
      nice -n 10 "$PY" -u "$T/scripts/compile_lora_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" \
        --ref-dir "$ref" --pack "$pack128" --label "lora_r${padded}_r128" --out "$out" > "$log" 2>&1
      ;;
  esac
  echo "DONE $kind padded=$padded used=$used" | tee -a "$T/logs/compile_round4_${kind}.progress"
done
