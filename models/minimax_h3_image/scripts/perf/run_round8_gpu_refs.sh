#!/bin/bash
set -euo pipefail
T=/data/junda/work/qsmall/h3perf
PY=/data/junda/h3img/venv/bin/python
R64=/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz
R128=/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz
D=cuda:1
cd "$T"
mkdir -p ref_round8 logs

# 5632 R64 already exists as a real near-full-tail capture (used=5600).
ln -sf ../ref_round6/exact/5632_block0_r64_u5600.pt ref_round8/5632_block0_style_r64_u5600.pt
ln -sf ../ref_round6/exact/5632_block0_base_u5600.pt ref_round8/5632_block0_base_u5600.pt

# 5632 R128 from the same real input prefix.
nice -n 10 "$PY" -u scripts/gpu_block_ref_prefix.py \
  --used 5600 --source "$T/ref_round4/4096_51/block0.pt" --pack "$R128" \
  --kind round8_5632_r128_u5600 \
  --output "$T/ref_round8/5632_block0_domokun_r128_u5600.pt" --device "$D" \
  > logs/gpu_round8_5632_r128.log 2>&1

for spec in "10240:r64" "12288:r64" "12288:r128" "20480:r64" "20480:r128"; do
  tier=${spec%%:*}; kind=${spec##*:}
  if [[ $kind == r64 ]]; then pack=$R64; name=style_r64; else pack=$R128; name=domokun_r128; fi
  nice -n 10 "$PY" -u scripts/gpu_edit_lora_ref.py \
    --internals "ref_round7/r7_${tier}_fulltail/dit_internals.pt" \
    --lora-pack "$pack" --device "$D" \
    --output "ref_round8/${tier}_block0_${name}.pt" \
    > "logs/gpu_round8_${tier}_${kind}.log" 2>&1
  echo "DONE $tier $kind"
done
echo GPU_REFS_DONE
