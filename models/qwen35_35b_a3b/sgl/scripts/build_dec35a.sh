#!/bin/sh
# Build the dec35a 35B decode kernel with the perf35d tip axnn.
#   build_dec35a.sh <bank pack> <out dir>
# The output is <out dir>/qwen35_decode_t1.axmodel.
set -e
PACK=${1:?"usage: build_dec35a.sh <bank pack> <out dir>"}
OUT=${2:?"usage: build_dec35a.sh <bank pack> <out dir>"}
AXNN=${AXNN:-/data/junda/work/npu-perf35d-tip/axnn}
PYTHON_BIN=${PYTHON_BIN:-/data/junda/work/npu-sgl/.venv/bin}
AXNN_PIN=d7ed1eaa0e92a2820c3c29a07eff9989f874e9c3

rev=$(git -C "$AXNN" rev-parse HEAD)
if [ "$rev" != "$AXNN_PIN" ]; then
    echo "$AXNN is $rev, expected the perf35d tip axnn $AXNN_PIN" >&2
    exit 1
fi

cd "$(dirname "$0")/.."
export PATH="$PYTHON_BIN:$PATH"
export PYTHONPATH="$PWD/python:$PWD/tests:$AXNN"
export RUN_MODE=CRUN
python scripts/build_decode_from_pack.py "$PACK" "$OUT"
