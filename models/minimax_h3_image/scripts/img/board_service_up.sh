#!/usr/bin/env bash
# Start the resident service on .209.  Text layers stream once from this host.
set -uo pipefail
: "${BOARD:?set BOARD=root@10.126.35.209}"
: "${SSHPASS:?set SSHPASS in the environment}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PORT=${PORT:-18500}
CACHE=${CACHE:-axmodels_board_v3}
TEXT_CACHE=${TEXT_CACHE:-axmodels_text256}
REFINER_ROWS=${REFINER_ROWS:-512}
LOG=${LOG:-$ROOT/logs/board_service_local.log}
mkdir -p "$ROOT/logs"

if python3 "$ROOT/scripts/board_service_client.py" health >/dev/null 2>&1; then
  echo "service already healthy on port $PORT"
  exit 0
fi

rm -f "$LOG"
setsid nohup bash -c "tar cf - -C '$ROOT/text_payload/layers' \$(seq -f 'layer_%03g.pt' 0 49) | \
  sshpass -e ssh -o StrictHostKeyChecking=no '$BOARD' \
  'bash /root/h3img/board_pkg/runner/board_service_run.sh --port $PORT --cache $CACHE --text-cache $TEXT_CACHE --refiner-rows $REFINER_ROWS'" \
  >"$LOG" 2>&1 &
echo $! > "$ROOT/logs/board_service_local.pid"
echo "service pipeline pid $(cat "$ROOT/logs/board_service_local.pid"), log $LOG"

deadline=$((SECONDS + 900))
while [ $SECONDS -lt $deadline ]; do
  if python3 "$ROOT/scripts/board_service_client.py" health >/tmp/h3img_service_health.json 2>/dev/null; then
    echo "SERVICE_READY"
    cat /tmp/h3img_service_health.json
    exit 0
  fi
  if ! kill -0 "$(cat "$ROOT/logs/board_service_local.pid")" 2>/dev/null; then
    echo "service pipeline exited; log follows" >&2
    tail -80 "$LOG" >&2
    exit 1
  fi
  sleep 5
done
echo "service startup timed out; log follows" >&2
tail -80 "$LOG" >&2
exit 1
