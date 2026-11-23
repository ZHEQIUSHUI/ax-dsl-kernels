#!/usr/bin/env bash
# Start the LoRA-capable resident service on .209 and hold the NPU lock for it.
set -uo pipefail
: "${BOARD:?set BOARD=root@10.126.35.209}"
: "${SSHPASS:?set SSHPASS in the environment}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TEXT_LAYERS=${TEXT_LAYERS:-/data/junda/work/qsmall/h3img/text_payload/layers}
LOG=${LOG:-$ROOT/logs/board_service_lora.log}
mkdir -p "$ROOT/logs"

if python3 "$ROOT/scripts/board_service_client_lora.py" health >/dev/null 2>&1; then
    echo "service already healthy"
    exit 0
fi

rm -f "$LOG"
setsid nohup bash -c "tar cf - -C '$TEXT_LAYERS' \$(seq -f 'layer_%03g.pt' 0 49) | \
  sshpass -e ssh -o StrictHostKeyChecking=no '$BOARD' \
  'sh /data/qiushui/lockrun.sh h3lora sh /mnt/ssd/qiushui/h3lora/pylib/scripts/board_service_run_lora.sh $*'" \
  >"$LOG" 2>&1 &
echo $! >"$ROOT/logs/board_service_lora_local.pid"
echo "service pipeline pid $(cat "$ROOT/logs/board_service_lora_local.pid"), log $LOG"

deadline=$((SECONDS + ${SERVICE_READY_TIMEOUT:-900}))
while [ $SECONDS -lt $deadline ]; do
    if python3 "$ROOT/scripts/board_service_client_lora.py" health >/tmp/h3lora_service_health.json 2>/dev/null; then
        echo SERVICE_READY
        cat /tmp/h3lora_service_health.json
        exit 0
    fi
    if ! kill -0 "$(cat "$ROOT/logs/board_service_lora_local.pid")" 2>/dev/null; then
        echo "service pipeline exited; log follows" >&2
        tail -100 "$LOG" >&2
        exit 1
    fi
    sleep 5
done
echo "service startup timed out" >&2
tail -100 "$LOG" >&2
exit 1
