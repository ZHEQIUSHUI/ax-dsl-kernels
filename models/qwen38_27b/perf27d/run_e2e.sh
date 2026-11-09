#!/bin/sh
# run_e2e.sh <plain|greedy|needle> <64k|120k> <kernels-dir> <tag> [n]
set -u
H=/data/qiushui/rel1109/27b
R=/data/qiushui/perf27d
MODE=$1; CTX=$2; K=$3; TAG=$4; N=${5:-16}
case $CTX in 64k) C=65536;; 120k) C=131072;; *) echo bad ctx; exit 2;; esac
case $MODE in plain) P=$R/p$CTX.txt;; greedy) P=$R/p$CTX.txt;; needle) P=$R/p${CTX}_needle.txt;; *) echo bad mode; exit 2;; esac
export LD_LIBRARY_PATH=/opt/lib
export GGML_AXERA_KERNEL_DIR=$K
T0=$(cat /sys/class/thermal/thermal_zone0/temp)
if [ "$MODE" = plain ]; then
  /data/qiushui/lockrun.sh perf27d $H/bin/llama-completion -m $H/qwen3.8-27b-mxfp4.gguf -ngl 99 -c $C -b 4096 -ub 4096 \
    -f $P -n 64 --seed 1234 -no-cnv --no-display-prompt > $R/$TAG.log 2>&1
else
  /data/qiushui/lockrun.sh perf27d $H/bin/llama-completion -m $H/qwen3.8-27b-mxfp4.gguf -ngl 99 -c $C -b 4096 -ub 4096 \
    -f $P -n $N --seed 1234 --temp 0 --top-k 1 -no-cnv --no-display-prompt > $R/$TAG.log 2>&1
fi
rc=$?
T1=$(cat /sys/class/thermal/thermal_zone0/temp)
echo "$MODE $CTX $TAG rc=$rc temp ${T0}->${T1}"
grep -aE 'prompt eval time|       eval time' $R/$TAG.log | tail -2
