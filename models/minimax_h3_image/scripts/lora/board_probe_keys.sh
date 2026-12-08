#!/bin/sh
# Probe board cache keys for the LoRA and no-LoRA DiT kernels. No NPU work.
set -eu

ROOT=${ROOT:-/mnt/ssd/qiushui/h3lora}
PY=${PY:-/root/h3img/venv/bin/python}
PROBE=$ROOT/pylib/scripts/probe_lora_key.py
PACK=$ROOT/packs/block0_character_r16.npz
LOG=$ROOT/logs
mkdir -p "$LOG"

run() {
    name=$1
    shift
    "$PY" "$PROBE" \
        --cache "$ROOT/cache" \
        --payload /root/h3img/payload \
        --ref /root/h3img/ref \
        --pack "$PACK" \
        --out "$LOG/$name.json" \
        "$@" >"$LOG/$name.log" 2>&1
    echo "$name"
}

run board_lora_key_s1536 --size 1024 --used 1075 --padded 1536
run board_base_key_s1536 --size 1024 --used 1075 --padded 1536 --base
run board_lora_key_s1280 --size 1024 --used 1075 --padded 1280 --host-bounds
run board_base_key_s1280 --size 1024 --used 1075 --padded 1280 --host-bounds --base
