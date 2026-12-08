#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
pack128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz
g512_a=2560,3072,3584,4096,4608,5120,5632,6144,6656
g512_b=7168,7680,8192,8704,9216,9728,10240
g1024=11264,12288,13312,14336,15360,16384,17408,18432,19456,20480
run() {
  local tag=$1 out=$2 tiers=$3 granule=$4
  nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py \
    --npu npu --sgl-python npu-r128/sgl-kernel-axera/python \
    --out "$out" --tiers "$tiers" --granule "$granule" \
    --lora-pack "$pack128" --rank 128 --label "$tag" \
    > "logs/compile_round8_${tag}.log" 2>&1
  echo "DONE $tag"
}
run r128_g512_a axmodels_round8/r128_g512_a "$g512_a" 512 &
run r128_g512_b axmodels_round8/r128_g512_b "$g512_b" 512 &
run r128_g1024 axmodels_round8/r128_g1024 "$g1024" 1024 &
wait
echo ALLDONE
