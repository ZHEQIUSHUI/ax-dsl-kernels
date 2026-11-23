#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
kernel_path=$T/npu/sgl-kernel-axera/python
pack64=$T/../h3lora/packs/block0_style_r64.npz
cd "$T/npu"
source script/npu_dev
export PYTHONPATH=$T/scripts:$kernel_path:${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1
export MINIMAX_H3_SIM_CYCLE_TRACE=0
PY=$T/npu/.venv/bin/python

run_case() {
  local kind=$1 padded=$2 used=$3 tail=$4
  local tag=tailfix_${kind}_${padded}_u${used}
  local refdir log
  case "$padded" in
    5632) refdir=$T/ref_round6/tailfix/5632 ;;
    16896) refdir=$T/ref_round6/tailfix/16896 ;;
  esac
  log=$T/logs/crun_${tag}.log
  case "$kind" in
    base)
      nice -n 10 "$PY" -u "$T/scripts/crun_dit_block.py" \
        --size "$padded" --used "$used" --padded "$padded" --ref-dir "$refdir" \
        --reference "$T/ref_round6/exact/${padded}_block0_base_u${used}.pt" \
        --runtime-bounds --runtime-granule 1024 --label "$tag" > "$log" 2>&1
      ;;
    final)
      nice -n 10 "$PY" -u "$T/scripts/crun_final_tier.py" \
        --size "$padded" --used "$used" --padded "$padded" --ref-dir "$refdir" \
        --reference "$refdir/${padded}_final_u${used}.pt" --tag "$tag" > "$log" 2>&1
      ;;
    r64)
      nice -n 10 "$PY" -u "$T/scripts/crun_dit_block_lora.py" \
        --size "$padded" --used "$used" --padded "$padded" --ref-dir "$refdir" \
        --lora-pack "$pack64" \
        --reference "$T/ref_round6/exact/${padded}_block0_r64_u${used}.pt" \
        --runtime-granule 1024 --tag "$tag" > "$log" 2>&1
      ;;
    *) echo "unknown kind: $kind" >&2; exit 2 ;;
  esac
  "$PY" -u "$T/scripts/check_tailfix_rows.py" \
    --output "$T/crun_out/$tag/output.pt" \
    --reference "$(case "$kind" in
      final) echo "$refdir/${padded}_final_u${used}.pt" ;;
      *) echo "$T/ref_round6/exact/${padded}_block0_${kind}_u${used}.pt" ;;
    esac)" \
    --reference-kind "$( [[ "$kind" == final ]] && echo final || echo block )" \
    --used "$used" --tail-start "$tail" > "$T/logs/rowcos_${tag}.log" 2>&1
  echo "DONE $tag"
}

run_group() {
  local padded=$1 used=$2 tail=$3
  run_case base "$padded" "$used" "$tail" & local p0=$!
  run_case final "$padded" "$used" "$tail" & local p1=$!
  run_case r64 "$padded" "$used" "$tail" & local p2=$!
  wait "$p0"; wait "$p1"; wait "$p2"
}

run_group 5632 5206 4608
run_group 5632 5600 4608
run_group 16896 16663 15872
