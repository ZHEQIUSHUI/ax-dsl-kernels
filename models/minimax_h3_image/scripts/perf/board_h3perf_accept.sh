#!/bin/sh
# One-lock acceptance suite: phase breakdown, 1024/2048 BRUN timings, full 1024 image.
ROOT=/mnt/ssd/qiushui/h3perf
cd "$ROOT" || exit 1
export LD_LIBRARY_PATH=/usr/local/axhelix/lib
export AXCL_DEVICE_ID=0
export PYTHONPATH="$ROOT/npu/axnn:$ROOT/npu/sgl-kernel-axera/python:$ROOT/scripts:/root/h3img/board_pkg/runner"
export MINIMAX_H3_REUSE_DIT_WORKSPACES=1
PY=/root/h3img/venv/bin/python
regs() { for r in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do printf "%s=" "$r"; devmem "$r"; done; }
run() { name=$1; shift; echo "=== $name START $(date +%T) ==="; "$@"; echo "=== $name RC=$? $(date +%T) ==="; }

echo "PRE"; regs
run phase "$PY" scripts/brun_launch_breakdown.py --cache axmodels_brun/baseline \
    --label launch_breakdown_phase_s1280 --warmup 3 --repeat 5 --out logs/bb_phase.json \
    > logs/bb_phase.log 2>&1
run bench1024 "$PY" scripts/brun_block_bench.py --size 1024 --rounds 3 --repeat 5 \
    --cache axmodels_brun/baseline --label brun_1024_opt --out logs/brun_1024_opt.json \
    > logs/brun_1024_opt.log 2>&1
run bench2048 "$PY" scripts/brun_block_bench.py --size 2048 --runtime-bounds --rounds 3 --repeat 5 \
    --cache axmodels_brun/baseline --label brun_2048_opt --out logs/brun_2048_opt.json \
    > logs/brun_2048_opt.log 2>&1

run smoke1024 "$PY" scripts/run_t2i_npu.py \
    --run-mode brun --inputs /root/h3img/board_pkg/inputs/t2i_1024.pt \
    --size 1024 --steps 1 --blocks 1 --cache /root/h3img/board_pkg/axmodels_board_v3 \
    --payload /root/h3img/payload --vae-weights /root/h3img/payload/vae_bf16.safetensors \
    --skip-vae --out "$ROOT/output/smoke_1024.png" --metrics "$ROOT/output/smoke_1024.json" \
    > logs/smoke_1024.log 2>&1

remain=$(grep -o 'remain=[0-9]*KB' /proc/ax_proc/mem_cmm_info | head -1 | tr -dc '0-9')
echo "CMM remain KB=$remain"
if [ -n "$remain" ] && [ "$remain" -lt 31457280 ]; then
    echo "=== full1024 SKIP: CMM remain < 30GB ==="
else
    run full1024 "$PY" scripts/run_t2i_npu.py \
        --run-mode brun --inputs /root/h3img/board_pkg/inputs/t2i_1024.pt \
        --size 1024 --steps 6 --blocks 50 --cache /root/h3img/board_pkg/axmodels_board_v3 \
        --payload /root/h3img/payload --vae-weights /root/h3img/payload/vae_bf16.safetensors \
        --save-latents --verbose --out "$ROOT/output/t2i_1024_h3perf.png" \
        --metrics "$ROOT/output/t2i_1024_h3perf.json" \
        > logs/full_1024_h3perf.log 2>&1
fi
echo "POST"; regs
