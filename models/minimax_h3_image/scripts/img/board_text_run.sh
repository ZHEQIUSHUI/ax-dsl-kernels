#!/usr/bin/env bash
set -uo pipefail

cd /root/h3img/board_pkg
export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export PYTHONPATH=/root/h3img/axnn:/root/h3img/board_pkg/runner
export AXCL_DEVICE_ID=0

layers=${LAYERS:-50}
prompt=${PROMPT_B64:+$(printf %s "$PROMPT_B64" | base64 -d)}
prompt=${prompt:-A photograph of an orange tabby cat sitting on a wooden windowsill in soft afternoon light. Sunlight falls across its fur, and a green garden is visible through the window behind it. Shallow depth of field, natural colors, fine fur detail.}
out=${TEXT_OUT:-output/prompt_embeds.pt}
metrics=${TEXT_METRICS:-output/text_npu.json}
samples=${TEXT_SAMPLES:-logs/text_cmm.csv}
: > "$samples"

for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
  printf 'CORE_BEFORE %s ' "$address"
  devmem "$address"
done

extra=()
if [ -n "${TEXT_IDS_PT:-}" ]; then
  extra+=(--ids-pt "$TEXT_IDS_PT")
else
  extra+=(--tokenizer /root/h3img/text_payload/tokenizer.json --prompt "$prompt")
fi

start_ns=$(date +%s%N)
# Background jobs in a non-interactive shell get stdin from /dev/null.  Keep a
# duplicate of the tar-stream fd before launching the sampler-enabled runner.
exec 3<&0
/root/h3img/venv/bin/python runner/run_text_npu.py \
  --run-mode brun --cache ${TEXT_CACHE:-axmodels_text256} \
  --embed /root/h3img/text_payload/embed_bf16.safetensors \
  --tar-stdin --layers "$layers" --resident-layers 1 \
  "${extra[@]}" --out "$out" --metrics "$metrics" <&3 &
pid=$!
echo "TEXT_PID $pid"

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
  sleep 1
done

wait "$pid"
rc=$?
end_ns=$(date +%s%N)
elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))
printf 'TEXT_SUMMARY {"exit_code":%d,"wall_seconds":%.3f,"cmm_peak_kb":%d,"cmm_peak_mib":%d}\n' \
  "$rc" "$(awk -v ms="$elapsed_ms" 'BEGIN {print ms/1000.0}')" "$peak_kb" "$((peak_kb / 1024))"
for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
  printf 'CORE_AFTER %s ' "$address"
  devmem "$address"
done
exit "$rc"
