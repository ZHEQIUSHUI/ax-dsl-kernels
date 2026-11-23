#!/bin/sh
# BRUN the same real block through the no-LoRA, zero, r16 and r64 graphs.
set -eu

ROOT=${ROOT:-/mnt/ssd/qiushui/h3lora}
PY=${PY:-/root/h3img/venv/bin/python}
BENCH=$ROOT/pylib/scripts/brun_block_lora_bench.py
REGS="0x392002ac 0x3d2002ac 0x412002ac 0x452002ac"

state() {
    echo "STATE $1"
    for reg in $REGS; do printf '%s=' "$reg"; devmem "$reg"; done
    grep CMM_USE_INFO /proc/ax_proc/mem_cmm_info | tail -1 || true
}

run() {
    label=$1
    pack=$2
    reference=$3
    state "before_$label"
    set -- \
        --size 1024 --padded 1280 --core-num 4 \
        --cache "$ROOT/cache" --warmup 3 --repeat 3 --rounds 3 \
        --label "$label" --reference "$reference" \
        --out "$ROOT/logs/brun_$label.json"
    if [ -n "$pack" ]; then
        set -- "$@" --lora-pack "$pack"
    fi
    "$PY" "$BENCH" "$@"
    state "after_$label"
}

head -5 /proc/ax_proc/npu/top_detail || true
run base_lora_s1280 "" "$ROOT/ref/1024_block0_character_zero.pt"
run unified_zero_s1280 "$ROOT/packs/block0_character_zero.npz" \
    "$ROOT/ref/1024_block0_character_zero.pt"
run r16_s1280 "$ROOT/packs/block0_character_r16.npz" \
    "$ROOT/ref/1024_block0_character_r16.pt"
run r64_s1280 "$ROOT/packs/block0_style_r64.npz" \
    "$ROOT/ref/1024_block0_style_r64.pt"
