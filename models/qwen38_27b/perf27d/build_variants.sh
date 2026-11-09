#!/bin/bash
# Build the q35_group profiling variants (same banks/packs as the release decode.group).
# Usage: build_variants.sh <skip> <outdir> [G]   skip: none|attn|gdn|mlp|all
set -u
skip=$1; out=$2; G=${3:-16}
export PS1=${PS1:-} PYTHONPATH=${PYTHONPATH:-}
source /data/junda/work/axdsl_env.sh > /dev/null 2>&1
D=/data/junda/work/qsmall/perf27d/ax-dsl-kernels/models/qwen38_27b
export PYTHONPATH=$D/decode QW_RANDOM=1 KVL=cell BC=256 CORES=4 WFMT=mx8 BLOCK=1 BANKS=1 KSTRIDE=1
export MODEL=/data/junda/k4090/cfg/Qwen3.8-27B WFMT4=1
rm -rf "$out"; mkdir -p "$out"
s=$(date +%s)
SKIP=$skip KV8=2 NAMESFX=_prof_${skip}_g$G KVX=1 DEC_SPLIT=1 LMAX=262144 STEPS=1 G=$G FIRST=0 \
  DUMP=$out/o nice python "$D/decode/q35_group.py" "$out/pack" > "$out/build.log" 2>&1 &
p=$!
while kill -0 $p 2>/dev/null; do
  if ls "$out"/o/grp/cache/group_kernel.*.compiled.axmodel "$out"/o/grp/compiled.axmodel >/dev/null 2>&1; then
    sleep 30
    kill -TERM $p 2>/dev/null
    break
  fi
  sleep 10
done
wait $p 2>/dev/null || true
f=$(ls -t "$out"/o/grp/cache/group_kernel.*.compiled.axmodel "$out"/o/grp/compiled.axmodel 2>/dev/null | head -1)
if [ -n "$f" ]; then cp "$f" "$out/qwen38_27b_group${G}_prof_${skip}_u${KV_UNROLL:-1}.axmodel"; echo "DONE skip=$skip G=$G u=${KV_UNROLL:-1} sim=${SIM:-1} rc=0 $(( $(date +%s) - s ))s $f" >> "$out/build.log"; else echo "FAILED skip=$skip G=$G $(( $(date +%s) - s ))s" >> "$out/build.log"; fi
