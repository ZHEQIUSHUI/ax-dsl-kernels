#!/bin/sh
# run_curve_3.sh <tag> <ctxdir> [runs]: release, u2, u4 back to back on the same dir
set -u
R=/data/qiushui/perf27d
N=${3:-20}
sh $R/run_variant.sh /data/qiushui/rel1109/27b/kernels/qwen38_27b_group16_gggagggagggaggga_mx4_kvc_c262144_npu4_kvf8_ks.axmodel "rel_$1" "$2" $N
sh $R/run_variant.sh $R/cand/kernels/qwen38_27b_group16_gggagggagggaggga_mx4_kvc_c262144_npu4_kvf8_ks.axmodel "u2_$1" "$2" $N
sh $R/run_variant.sh $R/cand4/kernels/qwen38_27b_group16_gggagggagggaggga_mx4_kvc_c262144_npu4_kvf8_ks.axmodel "u4_$1" "$2" $N
