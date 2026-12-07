#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/data2/qsmall/qimg21/dit/npu/axnn:/data2/qsmall/qimg21/dit/npu/sgl-kernel-axera/python
PY=/data2/qsmall/qimg21/dit/npu/.venv/bin/python
SCRIPT=/data2/qsmall/qimg21/dit/scripts/compile_qi21_axmodels.py
OUT=/data2/qsmall/qimg21/dit/output/axmodels

# 34 remaining base specs (excluding prefill:4352 and target:4096:256 which already have r64 & r128)
# Prioritize 2048^2 (prefill:16896, target:16384:256), 1024-multi (prefill:4608, target:4352:256), and 1-ref edit (prefill:8704, target:4096:4608)
BASE_SPECS=(
  prefill:16896 target:16384:256
  prefill:4608 target:4352:256
  prefill:8704 target:4096:4608
  prefill:1536 prefill:2816 prefill:5632 prefill:6656 prefill:9728 prefill:12800 prefill:17408 prefill:21504
  target:1024:256 target:1024:512
  target:2560:256 target:2560:512
  target:4096:512 target:4096:8704 target:4096:12800 target:4096:16896
  target:4352:512 target:4352:4608 target:4352:8704 target:4352:12800
  target:9472:256 target:9472:512 target:9472:4608 target:9472:8704
  target:16384:512 target:16384:4608
  target:16896:256 target:16896:512
)

R128_ARGS=()
R64_ARGS=()
for s in "${BASE_SPECS[@]}"; do
  R128_ARGS+=(--spec "${s}:r128")
  R64_ARGS+=(--spec "${s}:r64")
done

setsid nohup nice -n 10 "$PY" -u "$SCRIPT" "${R128_ARGS[@]}" --out "$OUT" \
  > /data2/qsmall/qimg21/dit/logs/compile_lora_r128_34.log 2>&1 < /dev/null &
PID1=$!
setsid nohup nice -n 10 "$PY" -u "$SCRIPT" "${R64_ARGS[@]}" --out "$OUT" \
  > /data2/qsmall/qimg21/dit/logs/compile_lora_r64_34.log 2>&1 < /dev/null &
PID2=$!
echo "LAUNCHED R128_PID=$PID1 R64_PID=$PID2"
sleep 2
ps -fp "$PID1" "$PID2"
