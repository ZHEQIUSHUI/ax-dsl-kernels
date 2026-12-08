#!/usr/bin/env bash
set -uo pipefail
cd /root/h3img/board_pkg
export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export PYTHONPATH=/root/h3img/axnn:/root/h3img/board_pkg/runner
export AXCL_DEVICE_ID=0
mkdir -p logs output
echo $$ > logs/service.pid
exec /root/h3img/venv/bin/python runner/run_service_npu.py "$@"
