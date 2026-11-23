#!/bin/sh
# Board acceptance suite for the framework-free h3img runtime.
# Run only through /data/qiushui/lockrun.sh h3img <this script>.
set -eu

BASE=/root/h3img
PY="$BASE/pyrt_venv/bin/python"
REL=/mnt/ssd/qiushui/h3img/release/MiniMax-H3-Image-AX8860
REF="$BASE/ref"
OUT="$BASE/pyrt_out"
LOGS="$BASE/logs"
PORT=18500
SVC=

export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export AXCL_DEVICE_ID=0
export PYTHONPATH="$BASE/pyrt"

mkdir -p "$OUT" "$LOGS" "$OUT/service"

check_regs() {
    phase=$1
    for reg in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
        value=$(devmem "$reg" 2>/dev/null || true)
        printf '%s %s %s\n' "$phase" "$reg" "$value"
        [ "$value" = "0x0000000F" ] || {
            echo "UNHEALTHY_CORE $reg=$value" >&2
            return 90
        }
    done
}

run_stage() {
    stage=$1
    size=$2
    log=$3
    metrics=$4
    check_regs "before-$stage-$size"
    "$PY" "$BASE/scripts/pyrt_smoke.py" \
        --release "$REL" --ref "$REF" --stage "$stage" --size "$size" \
        --out-dir "$OUT" --metrics "$metrics" > "$log" 2>&1
    check_regs "after-$stage-$size"
}

cleanup() {
    if [ -n "$SVC" ] && kill -0 "$SVC" 2>/dev/null; then
        kill -TERM "$SVC" 2>/dev/null || true
        wait "$SVC" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# Set PYRT_SKIP_STAGES=1 when the per-stage logs from an earlier lock run are
# already present and only the resident-service acceptance needs rerunning.
if [ "${PYRT_SKIP_STAGES:-0}" != 1 ]; then
    run_stage dit-small 2048 "$LOGS/pyrt_2048_block.log" "$OUT/dit_2048.json"
    run_stage six-steps 1024 "$LOGS/pyrt_six_1024.log" "$OUT/six_1024.json"
    run_stage six-steps 2048 "$LOGS/pyrt_six_2048.log" "$OUT/six_2048.json"
fi

check_regs before-service
"$PY" -m h3img.serve \
    --release "$REL" --out-dir "$OUT/service" --port "$PORT" \
    > "$LOGS/pyrt_service.log" 2>&1 &
SVC=$!
echo "$SVC" > "$OUT/service.pid"

ready=0
i=0
while [ "$i" -lt 300 ]; do
    if curl -fsS "http://127.0.0.1:$PORT/health" > "$OUT/service/health_startup.json"; then
        ready=1
        break
    fi
    kill -0 "$SVC" 2>/dev/null || break
    i=$((i + 1))
    sleep 1
done
[ "$ready" = 1 ] || { echo "SERVICE_NOT_READY" >&2; exit 91; }

request() {
    tag=$1
    size=$2
    steps=$3
    blocks=$4
    save=$5
    request_json="$OUT/service/request_$tag.json"
    response_json="$OUT/service/response_$tag.json"
    "$PY" - "$BASE/ref/npy/prompt.txt" "$size" "$steps" "$blocks" "$tag" "$save" > "$request_json" <<'PY'
import json
import sys

path, size, steps, blocks, tag, save = sys.argv[1:]
prompt = open(path, encoding="utf-8").read().strip()
print(json.dumps({
    "prompt": prompt,
    "seed": 42,
    "size": int(size),
    "steps": int(steps),
    "blocks": int(blocks),
    "tag": tag,
    "out": f"{tag}.png",
    "save_latents": save == "1",
    "save_embeds": save == "1",
}, ensure_ascii=False))
PY
    cat /proc/ax_proc/npu/top_detail > "$OUT/service/top_before_$tag.txt" 2>/dev/null || true
    curl -fsS --max-time 900 -H 'Content-Type: application/json' \
        --data-binary "@$request_json" "http://127.0.0.1:$PORT/generate" > "$response_json"
    curl -fsS "http://127.0.0.1:$PORT/health" > "$OUT/service/health_after_$tag.json"
    cat /proc/ax_proc/mem_cmm_info > "$OUT/service/cmm_after_$tag.txt" 2>/dev/null || true
    "$PY" - "$response_json" <<'PY'
import json, sys
record = json.load(open(sys.argv[1], encoding="utf-8"))
if not record.get("ok"):
    raise SystemExit(record)
print("REQUEST", record["tag"], record["size"], record["seconds"]["total"], record["cmm_kb"])
PY
}

# One short real-prompt request warms first-execution paths, then measure two
# full requests with the same input as the previous resident service.
request warm1024 1024 1 1 0
request a1024 1024 6 50 1
request a2048 2048 6 50 1

curl -fsS "http://127.0.0.1:$PORT/loras" > "$OUT/service/loras.json"
lora_code=$(curl -sS -o "$OUT/service/loras_reject.json" -w '%{http_code}' \
    -H 'Content-Type: application/json' \
    --data '{"prompt":"x","loras":[{"name":"probe","scale":1.0}]}' \
    "http://127.0.0.1:$PORT/generate")
echo "$lora_code" > "$OUT/service/loras_reject_code.txt"
[ "$lora_code" = 400 ] || { echo "LORA_REJECT_HTTP=$lora_code" >&2; exit 92; }

curl -fsS "http://127.0.0.1:$PORT/health" > "$OUT/service/health_final.json"
cat /proc/ax_proc/mem_cmm_info > "$OUT/service/cmm_before_stop.txt" 2>/dev/null || true
kill -TERM "$SVC"
wait "$SVC" || true
SVC=
sleep 3
cat /proc/ax_proc/mem_cmm_info > "$OUT/service/cmm_after_stop.txt" 2>/dev/null || true
check_regs after-service

echo SUITE_OK
