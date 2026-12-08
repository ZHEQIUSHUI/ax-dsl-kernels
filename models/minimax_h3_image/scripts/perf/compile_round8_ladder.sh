#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
PY=$T/npu/.venv/bin/python
pack64=/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz
pack128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz

g512_a=2560,3072,3584,4096,4608,5120,5632,6144,6656
g512_b=7168,7680,8192,8704,9216,9728,10240
g1024=11264,12288,13312,14336,15360,16384,17408,18432,19456,20480

run() {
  local tag=$1 npu=$2 out=$3 tiers=$4 granule=$5 pack=$6 rank=$7
  nice -n 10 "$PY" -u scripts/compile_round8_edit_lora.py \
    --npu "$npu" --out "$out" --tiers "$tiers" \
    --granule "$granule" --lora-pack "$pack" --rank "$rank" --label "$tag" \
    > "logs/compile_round8_${tag}.log" 2>&1
  echo "DONE $tag"
}

run r64_g512_a npu axmodels_round8/r64_g512_a "$g512_a" 512 "$pack64" 64 &
run r64_g512_b npu axmodels_round8/r64_g512_b "$g512_b" 512 "$pack64" 64 &
run r64_g1024 npu axmodels_round8/r64_g1024 "$g1024" 1024 "$pack64" 64 &
run r128_g512_a npu-r128 axmodels_round8/r128_g512_a "$g512_a" 512 "$pack128" 128 &
run r128_g512_b npu-r128 axmodels_round8/r128_g512_b "$g512_b" 512 "$pack128" 128 &
run r128_g1024 npu-r128 axmodels_round8/r128_g1024 "$g1024" 1024 "$pack128" 128 &
wait
echo ALLDONE
