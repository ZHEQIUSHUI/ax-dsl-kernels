#!/usr/bin/env bash
# Run the whole text -> DiT -> VAE pipeline on .209 from the 4090 host.
# Requires BOARD, SSHPASS, and the deployed /root/h3img tree.
set -euo pipefail
: "${BOARD:?set BOARD=root@10.126.35.209}"
: "${SSHPASS:?set SSHPASS in the environment}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
prompt=${1:-A photograph of an orange tabby cat sitting on a wooden windowsill in soft afternoon light. Sunlight falls across its fur, and a green garden is visible through the window behind it. Shallow depth of field, natural colors, fine fur detail.}
tag=${TAG:-prompt}
b64=$(printf %s "$prompt" | base64 -w0)
layers=${LAYERS:-50}

tar cf - -C "$ROOT/text_payload/layers" $(seq -f 'layer_%03g.pt' 0 $((layers - 1))) | \
  sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" \
  "PROMPT_B64='$b64' LAYERS=$layers TEXT_OUT=output/prompt_embeds.pt TEXT_METRICS=output/text_${tag}.json TEXT_SAMPLES=logs/text_${tag}_cmm.csv bash /root/h3img/board_pkg/runner/board_text_run.sh"

sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" \
  "CACHE=${CACHE:-axmodels_board_v3} PROMPT_EMBEDS=output/prompt_embeds.pt OUT=output/t2i_${tag}.png METRICS=output/t2i_${tag}.json SAMPLES=logs/t2i_${tag}_cmm.csv SUMMARY=output/t2i_${tag}_run.json bash /root/h3img/board_pkg/runner/run_full_1024_measured_v3.sh"

mkdir -p "$ROOT/board_out"
sshpass -e ssh -o StrictHostKeyChecking=no "$BOARD" \
  "tar cf - -C /root/h3img/board_pkg output/t2i_${tag}.png output/t2i_${tag}.json output/text_${tag}.json output/t2i_${tag}_run.json logs/t2i_${tag}_cmm.csv logs/text_${tag}_cmm.csv" | \
  tar xf - --no-same-owner -C "$ROOT/board_out"
echo "PNG $ROOT/board_out/output/t2i_${tag}.png"
