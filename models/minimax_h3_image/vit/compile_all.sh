#!/bin/bash
set -u
cd /data/junda/work/qsmall/h3vit
export PYTHONPATH=/data/junda/work/qsmall/h3img/npu/axnn:/data/junda/work/qsmall/h3img/npu/torch_axera/third_party
PY=/data/junda/work/qsmall/h3img/npu/.venv/bin/python
for cap in 5120 8192 12800; do
  echo "=== START cap=$cap $(date +%T) ==="
  VIT_QUIET_LOG=1 VIT_CAP=$cap nice -n 10 $PY kernels/compile_vit.py \
    --cap $cap --out build/vit_axmodels/cap$cap 2>&1 | tail -n 40
  echo "=== DONE cap=$cap rc=${PIPESTATUS[0]} $(date +%T) ==="
done
