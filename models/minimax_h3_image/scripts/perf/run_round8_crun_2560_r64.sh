#!/bin/bash
set -eu
T=/data/junda/work/qsmall/h3perf
cd "$T"
nice -n 10 npu/.venv/bin/python -u scripts/crun_round8_edit_lora.py \
  --npu npu --internals ref_round7/r7_2560_fulltail/dit_internals.pt \
  --padded 2560 --granule 512 --axmodels axmodels_round8/r64_g512_a \
  --lora-pack /data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz \
  --mode lora --reference ref_round8/2560_block0_style_r64.pt \
  --base-reference ref_round8/2560_block0_style_r64.pt \
  --out logs/crun_round8_r64_2560.json \
  --save-output crun_out/round8_r64_2560/output.pt \
  > logs/crun_round8_r64_2560.log 2>&1
echo DONE
