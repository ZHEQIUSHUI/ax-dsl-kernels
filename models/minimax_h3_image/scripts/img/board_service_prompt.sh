#!/usr/bin/env bash
# One command: ensure the service is up, run one prompt, pull the PNG + JSON.
set -euo pipefail
: "${BOARD:?set BOARD=root@10.126.35.209}"
: "${SSHPASS:?set SSHPASS in the environment}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
prompt=${1:?usage: board_service_prompt.sh "prompt" [tag]}
tag=${2:-prompt}
size=${SIZE:-1024}
seed=${SEED:-42}
steps=${STEPS:-6}

"$ROOT/scripts/board_service_up.sh"
python3 "$ROOT/scripts/board_service_client.py" generate \
  --prompt "$prompt" --seed "$seed" --size "$size" --steps "$steps" \
  --out "${tag}_${size}.png" --tag "$tag" --save-embeds > "$ROOT/logs/service_${tag}.json"

mkdir -p "$ROOT/board_out_service"
sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" \
  "tar cf - -C /root/h3img/board_pkg/output ${tag}_${size}.png ${tag}_${size}.json ${tag}_${size}.embeds.pt" | \
  tar xf - --no-same-owner -C "$ROOT/board_out_service"
echo "PNG $ROOT/board_out_service/${tag}_${size}.png"
