#!/usr/bin/env bash
set -uo pipefail

cd /root/h3img/board_pkg
export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export PYTHONPATH=/root/h3img/axnn:/root/h3img/board_pkg/runner
export AXCL_DEVICE_ID=0

out=${OUT:-output/t2i_1024_v3.png}
metrics=${METRICS:-output/t2i_1024_v3.json}
samples=${SAMPLES:-logs/full_1024_v3_cmm.csv}
summary=${SUMMARY:-output/full_1024_v3_run.json}
extra=()
if [ -n "${PROMPT_EMBEDS:-}" ]; then extra+=(--prompt-embeds "$PROMPT_EMBEDS"); fi
if [ -n "${EXTRA_ARGS:-}" ]; then read -r -a _extra <<< "$EXTRA_ARGS"; extra+=("${_extra[@]}"); fi
: > "$samples"

echo "START $(date -Ins)"
start_ns=$(date +%s%N)
for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
  printf 'CORE_BEFORE %s ' "$address"
  devmem "$address"
done

/root/h3img/venv/bin/python runner/run_t2i_npu.py \
  --run-mode brun --inputs inputs/t2i_1024.pt --size 1024 \
  --steps 6 --blocks 50 --cache "${CACHE:-axmodels_board_v2}" \
  --payload /root/h3img/payload \
  --vae-weights /root/h3img/payload/vae_bf16.safetensors \
  --save-latents --verbose --out "$out" --metrics "$metrics" "${extra[@]}" &
pid=$!
echo "BRUN_PID $pid"

peak_kb=0
while true; do
  state=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ')
  [ -z "$state" ] && break
  [ "$state" = "Z" ] && break
  used_kb=$(grep CMM_USE_INFO -A1 /proc/ax_proc/mem_cmm_info | tail -1 | sed -n 's/.*used=\([0-9][0-9]*\)KB.*/\1/p')
  if [ -n "$used_kb" ]; then
    echo "$(date +%s%N),$used_kb" >> "$samples"
    if [ "$used_kb" -gt "$peak_kb" ]; then peak_kb=$used_kb; fi
  fi
  sleep 2
done

wait "$pid"
rc=$?
end_ns=$(date +%s%N)
elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))
printf '{"exit_code":%d,"wall_seconds":%.3f,"cmm_peak_kb":%d,"cmm_peak_mib":%d}\n' \
  "$rc" "$(awk -v ms="$elapsed_ms" 'BEGIN {print ms/1000.0}')" "$peak_kb" "$((peak_kb / 1024))" | tee "$summary"
echo "END $(date -Ins)"
for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
  printf 'CORE_AFTER %s ' "$address"
  devmem "$address"
done
exit "$rc"
