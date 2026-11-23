#!/bin/sh
# Board-side resident service body. The caller holds /data/qiushui/.npu_lock.
set -eu

ROOT=${ROOT:-/mnt/ssd/qiushui/h3lora}
cd "$ROOT"
mkdir -p logs output
echo $$ >logs/service.pid
exec env \
    LD_LIBRARY_PATH=/usr/local/axhelix/lib \
    AXCL_DEVICE_ID=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$ROOT/pylib:$ROOT/pylib/scripts:/root/h3img/board_pkg/runner:/root/h3img/axnn" \
    /root/h3img/venv/bin/python "$ROOT/pylib/scripts/run_service_npu.py" \
    --host 0.0.0.0 \
    --port 18501 \
    --cache "$ROOT/cache" \
    --text-cache /root/h3img/board_pkg/axmodels_text256 \
    --payload /root/h3img/payload \
    --vae-weights /root/h3img/payload/vae_bf16.safetensors \
    --text-embed /root/h3img/text_payload/embed_bf16.safetensors \
    --tokenizer /root/h3img/text_payload/tokenizer.json \
    --out-dir "$ROOT/output" \
    --log-dir "$ROOT/logs" \
    --lora-dir "$ROOT/loras_src" \
    "$@"
