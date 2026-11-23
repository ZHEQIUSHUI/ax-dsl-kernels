#!/usr/bin/env bash
# Stop the LoRA service by exact PID and verify CMM/register release.
set -uo pipefail
: "${BOARD:?set BOARD=root@10.126.35.209}"
: "${SSHPASS:?set SSHPASS in the environment}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)

pid=$(sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" \
    'cat /mnt/ssd/qiushui/h3lora/logs/service.pid 2>/dev/null' | tr -d '\r')
if [ -n "${pid:-}" ]; then
    echo "stopping remote service pid $pid"
    sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" "kill -TERM '$pid' 2>/dev/null || true"
    for _ in $(seq 1 30); do
        if ! sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" "test -d /proc/$pid"; then
            break
        fi
        sleep 1
    done
fi
local_pid=$(cat "$ROOT/logs/board_service_lora_local.pid" 2>/dev/null || true)
if [ -n "${local_pid:-}" ] && kill -0 "$local_pid" 2>/dev/null; then
    kill "$local_pid" 2>/dev/null || true
fi
sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" \
    'for r in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do printf "%s=" $r; devmem $r; done; grep CMM_USE_INFO /proc/ax_proc/mem_cmm_info | tail -1'
