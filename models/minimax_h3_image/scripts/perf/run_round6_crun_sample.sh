#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
kind=${1:?usage: run_round6_crun_sample.sh base|final|r64|r128 TIER}
tier=${2:?missing padded tier}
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

used_for() {
  case "$1" in
    1536) echo 1281 ;;
    4608) echo 4353 ;;
    8704) echo 8091 ;;
    *) echo $(($1 - 900)) ;;
  esac
}

granule_for() {
  case "$1" in
    1536|4608) echo 256 ;;
    *) echo 1024 ;;
  esac
}

used=$(used_for "$tier")
granule=$(granule_for "$tier")
ref=$T/ref_round6/tiers/$tier
tag=round6_${kind}_${tier}_g${granule}_u${used}
log=$T/logs/crun_${tag}.log
cd "$worktree"
source script/npu_dev
export PYTHONPATH=$T/scripts:$kernel_path:${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1
export MINIMAX_H3_SIM_CYCLE_TRACE=0
PY=$T/npu/.venv/bin/python

case "$kind" in
  base)
    nice -n 10 "$PY" -u "$T/scripts/crun_dit_block.py" \
      --size "$tier" --used "$used" --padded "$tier" --ref-dir "$ref" \
      --runtime-bounds --runtime-granule "$granule" --label "$tag" > "$log" 2>&1
    ;;
  final)
    nice -n 10 "$PY" -u "$T/scripts/crun_final_tier.py" \
      --size "$tier" --used "$used" --padded "$tier" --ref-dir "$ref" \
      --reference "$ref/${tier}_final.pt" --tag "$tag" > "$log" 2>&1
    ;;
  r64)
    nice -n 10 "$PY" -u "$T/scripts/crun_dit_block_lora.py" \
      --size "$tier" --used "$used" --padded "$tier" --ref-dir "$ref" \
      --lora-pack "$pack64" --reference "$ref/${tier}_block0_style_r64.pt" \
      --runtime-granule "$granule" --tag "$tag" > "$log" 2>&1
    ;;
  r128)
    nice -n 10 "$PY" -u "$T/scripts/crun_dit_block_lora.py" \
      --size "$tier" --used "$used" --padded "$tier" --ref-dir "$ref" \
      --lora-pack "$pack128" --reference "$ref/${tier}_block0_domokun_r128.pt" \
      --runtime-granule "$granule" --tag "$tag" > "$log" 2>&1
    ;;
esac
echo "$tag DONE"
