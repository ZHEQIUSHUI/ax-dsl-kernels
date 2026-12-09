#!/bin/bash
source /data/junda/work/sgl_env.sh >/dev/null 2>&1
set -euo pipefail
cd "$(dirname "$0")"

LAYERS=${LAYERS:-28}
CONTEXT=${CONTEXT:-16384}
OUT=${OUT:-out/build_c${CONTEXT}}
KERNELS=${KERNELS:-../kernels}
NAME=${NAME:-moss_td_prefill256_mx8_c${CONTEXT}_npu4}
LOG=${LOG:-build_${NAME}.log}
export RUN_MODE=CRUN

rm -rf "$OUT"
mkdir -p "$OUT" "$KERNELS"
marker="$OUT/.compile_start"
touch "$marker"
start=$(date +%s)

nice -n 10 python3 -u build_text.py "$OUT" --layers "$LAYERS" --context "$CONTEXT" > "$LOG" 2>&1 &
pid=$!
found=""
last_sz=0
stable=0
while kill -0 "$pid" 2>/dev/null; do
  hit=$(find "$OUT" -name '*.compiled.axmodel' -newer "$marker" 2>/dev/null | head -n 1 || true)
  if [ -n "$hit" ]; then
    sz=$(stat -c%s "$hit" 2>/dev/null || echo 0)
    if [ "$sz" -gt 0 ] && [ "$sz" = "$last_sz" ]; then
      stable=$((stable + 1))
      if [ "$stable" -ge 2 ]; then
        found="$hit"
        kill -TERM "$pid" 2>/dev/null || true
        break
      fi
    else
      last_sz=$sz
      stable=0
    fi
  fi
  sleep 2
done
wait "$pid" 2>/dev/null || true
if [ -z "$found" ]; then
  found=$(find "$OUT" -name '*.compiled.axmodel' -newer "$marker" 2>/dev/null | head -n 1 || true)
fi
if [ -z "$found" ]; then
  echo "FAILED: no compiled axmodel found"
  tail -n 40 "$LOG"
  exit 1
fi
dst="$KERNELS/${NAME}.axmodel"
cp "$found" "$dst"
python3 board_io.py "$dst"
echo "PREFILL DONE $(( $(date +%s) - start ))s -> $dst ($(stat -c%s "$dst") bytes)"
