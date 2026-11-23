#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
kind=${1:?usage: compile_round6_ladder.sh base|final|r64|r128 [tiers] [granule]}
tiers=${2:-"5632 6656 7680 8704 9728 10752 11776 12800 13824 14848 15872 16896"}
granule=${3:-1024}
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
    1536) echo 1281 ;;
    4608) echo 4353 ;;
    8704) echo 8091 ;;
    *) echo $(($1 - 900)) ;;
  esac
}

for padded in $tiers; do
  used=$(used_for "$padded")
  ref=$T/ref_round6/tiers/$padded
  if [[ ! -e "$ref/${padded}_block0.pt" ]]; then
    echo "missing refs for padded=$padded: $ref" >&2
    exit 2
  fi
  log=$T/logs/compile_round6_${kind}_${padded}_g${granule}.log
  case "$kind" in
    base)
      out=$T/axmodels_round6/base_r${padded}_g${granule}
      nice -n 10 "$PY" -u "$T/scripts/compile_block_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" --runtime-bounds \
        --runtime-granule "$granule" --ref-dir "$ref" \
        --label "round6_base_r${padded}_g${granule}" --out "$out" > "$log" 2>&1
      ;;
    final)
      out=$T/axmodels_round6/final_r${padded}
      nice -n 10 "$PY" -u "$T/scripts/compile_final_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" \
        --ref-dir "$ref" --label "round6_final_r${padded}" --out "$out" > "$log" 2>&1
      ;;
    r64)
      out=$T/axmodels_round6/lora_r${padded}_g${granule}
      nice -n 10 "$PY" -u "$T/scripts/compile_lora_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" --runtime-granule "$granule" \
        --ref-dir "$ref" --pack "$pack64" \
        --label "round6_lora_r${padded}_g${granule}" --out "$out" > "$log" 2>&1
      ;;
    r128)
      out=$T/axmodels_round6/lora_r${padded}_g${granule}_r128
      nice -n 10 "$PY" -u "$T/scripts/compile_lora_axmodel.py" \
        --size "$padded" --used "$used" --padded "$padded" --runtime-granule "$granule" \
        --ref-dir "$ref" --pack "$pack128" \
        --label "round6_lora_r${padded}_g${granule}_r128" --out "$out" > "$log" 2>&1
      ;;
  esac
  echo "DONE $kind padded=$padded granule=$granule used=$used" \
    | tee -a "$T/logs/compile_round6_${kind}_g${granule}.progress"
done
