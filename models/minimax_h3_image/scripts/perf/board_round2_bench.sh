#!/bin/sh
# Run the round-2 block benchmarks and full 1024 image once the board is free.
# Invoke the whole script under lockrun; do not run individual NPU commands outside it.
set -eu

ROOT=/mnt/ssd/qiushui/h3perf
CACHE=$ROOT/axmodels_round2_board
OUT=$ROOT/round2_out
PY=/root/h3img/venv/bin/python

mkdir -p "$CACHE" "$OUT/logs" "$OUT"
cd "$ROOT"
export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export AXCL_DEVICE_ID=0
export PYTHONPATH="$ROOT/npu/axnn:$ROOT/npu/sgl-kernel-axera/python:$ROOT/scripts:/root/h3img/board_pkg/runner"
export MINIMAX_H3_REUSE_DIT_WORKSPACES=1

regs() {
    for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
        printf '%s=' "$address"
        devmem "$address"
    done
}

check_regs() {
    for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
        value=$(devmem "$address")
        if [ "$value" != "0x0000000F" ]; then
            echo "unhealthy core register $address=$value" >&2
            exit 8
        fi
    done
}

run() {
    name=$1
    shift
    log=$OUT/logs/$name.log
    echo "=== $name START $(date +%T) ==="
    if "$@" >"$log" 2>&1; then
        echo "=== $name OK $(date +%T) ==="
    else
        rc=$?
        echo "=== $name FAIL rc=$rc $(date +%T), log=$log ===" >&2
        tail -n 80 "$log" >&2 || true
        exit "$rc"
    fi
    tail -n 8 "$log" || true
}

check_regs
echo "PRE $(date -Iseconds)" >"$OUT/health.log"
regs | tee -a "$OUT/health.log"
cat /proc/ax_proc/npu/top_detail >"$OUT/top_detail_pre.txt" 2>&1 || true
cat /proc/ax_proc/mem_cmm_info >"$OUT/cmm_pre.txt" 2>&1 || true

run bench_1024_r1280 "$PY" scripts/brun_block_bench.py \
    --size 1024 --used 1075 --padded 1280 --runtime-bounds \
    --cache "$CACHE" --label r2_1024_r1280 --rounds 3 --repeat 5 \
    --out "$OUT/brun_1024_r1280.json"
check_regs

run bench_1024_r1536 "$PY" scripts/brun_block_bench.py \
    --size 1024 --used 1075 --padded 1536 --runtime-bounds \
    --cache "$CACHE" --label r2_1024_r1536 --rounds 3 --repeat 5 \
    --out "$OUT/brun_1024_r1536.json"
check_regs

run bench_2048_r4352 "$PY" scripts/brun_block_bench.py \
    --size 2048 --used 4147 --padded 4352 --runtime-bounds \
    --cache "$CACHE" --label r2_2048_r4352 --rounds 3 --repeat 5 \
    --out "$OUT/brun_2048_r4352.json"
check_regs

run bench_2048_r4608 "$PY" scripts/brun_block_bench.py \
    --size 2048 --used 4147 --padded 4608 --runtime-bounds \
    --cache "$CACHE" --label r2_2048_r4608 --rounds 3 --repeat 5 \
    --out "$OUT/brun_2048_r4608.json"
check_regs

run bench_1024_r1280_lora64 "$PY" scripts/brun_block_lora_bench.py \
    --size 1024 --used 1075 --padded 1280 --runtime-bounds \
    --cache "$CACHE" --label r2_1024_r1280_lora64 --rounds 3 --repeat 5 \
    --lora-pack "$ROOT/round2_data/block0_style_r64.npz" \
    --reference "$ROOT/round2_data/1024_block0_style_r64.pt" \
    --out "$OUT/brun_1024_r1280_lora64.json"
check_regs

remain=$(grep -o 'remain=[0-9]*KB' "$OUT/cmm_pre.txt" | head -1 | tr -dc '0-9')
echo "CMM remain KB before full image: ${remain:-unknown}"
if [ -n "$remain" ] && [ "$remain" -lt 31457280 ]; then
    echo "full-image runs skipped: CMM remain < 30 GiB" | tee -a "$OUT/health.log"
else
    run full_1024_r1280 "$PY" scripts/run_t2i_npu.py \
        --run-mode brun --inputs /root/h3img/board_pkg/inputs/t2i_1024.pt \
        --size 1024 --steps 6 --blocks 50 --padded 1280 --runtime-bounds \
        --cache "$CACHE" --payload /root/h3img/payload \
        --vae-weights /root/h3img/payload/vae_bf16.safetensors \
        --save-latents --verbose --out "$OUT/t2i_1024_r1280.png" \
        --metrics "$OUT/t2i_1024_r1280.json"
    check_regs

    run full_1024_r1536 "$PY" scripts/run_t2i_npu.py \
        --run-mode brun --inputs /root/h3img/board_pkg/inputs/t2i_1024.pt \
        --size 1024 --steps 6 --blocks 50 --padded 1536 --runtime-bounds \
        --cache "$CACHE" --payload /root/h3img/payload \
        --vae-weights /root/h3img/payload/vae_bf16.safetensors \
        --save-latents --verbose --out "$OUT/t2i_1024_r1536.png" \
        --metrics "$OUT/t2i_1024_r1536.json"
    check_regs
fi

echo "POST $(date -Iseconds)" >>"$OUT/health.log"
regs | tee -a "$OUT/health.log"
cat /proc/ax_proc/npu/top_detail >"$OUT/top_detail_post.txt" 2>&1 || true
cat /proc/ax_proc/mem_cmm_info >"$OUT/cmm_post.txt" 2>&1 || true
echo "ROUND2 DONE $(date -Iseconds)"
