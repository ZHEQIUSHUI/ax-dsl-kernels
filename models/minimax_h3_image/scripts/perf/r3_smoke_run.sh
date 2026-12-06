#!/bin/sh
set -u

ROOT=/mnt/ssd/qiushui/h3opt
CLI=/root/qiushui/h3/lr4/axdiffusion-cli
LOCK=/root/qiushui/lockrun.sh
OLD=/mnt/ssd/qiushui/h3img/hf/MiniMax-H3-Image-AX8860
NEW=$ROOT/model
MATRIX=${MATRIX:-$ROOT/smoke_r3/matrix.tsv}
OUT=$ROOT/out/r3
LOGS=$ROOT/logs/r3
STATUS=${STATUS:-$ROOT/smoke_r3/status.tsv}
PROMPT_BASE="A cat"
PROMPT_EDIT="Turn the scene into a watercolor painting"

export LD_LIBRARY_PATH=/opt/lib:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT" "$LOGS" "$ROOT/smoke_r3"
: >> "$STATUS"

while IFS='|' read -r id mode size lora images references; do
  [ -n "$id" ] || continue
  for impl in old new; do
    tag=${impl}_${id}
    log=$LOGS/${tag}.log
    if [ -s "$OUT/${tag}_0.png" ] && [ -s "$OUT/${tag}_1.png" ]; then
      echo "SKIP $tag"
      continue
    fi
    model=$OLD
    [ "$impl" = new ] && model=$NEW
    prompt=$PROMPT_BASE
    case "$mode" in
      edit*) prompt=$PROMPT_EDIT ;;
    esac
    set -- --model "$model" --prompt "$prompt" --size "$size" --seed 7 \
      --steps 1 --blocks 2 --repeat 2 --out "$OUT/${tag}.png"
    if [ -n "$lora" ]; then
      set -- "$@" --lora-dir "$ROOT/loras" --lora "$lora"
    fi
    for image in $images; do
      set -- "$@" --image "$ROOT/$image"
    done
    echo "RUN $tag $(date +%s) mode=$mode size=$size lora=$lora images=$images"
    "$LOCK" h3opt "$CLI" "$@" > "$log" 2>&1
    rc=$?
    padded=$(grep -ao '"padded":[0-9.]*' "$log" | tail -1 | cut -d: -f2)
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$impl" "$rc" "$padded" "$(date +%s)" >> "$STATUS"
    if [ "$rc" -ne 0 ]; then
      echo "FAIL $tag rc=$rc"
      tail -8 "$log"
    else
      echo "OK $tag padded=$padded"
    fi
  done
done < "$MATRIX"
echo "SMOKE_MATRIX_DONE $(date +%s)"
