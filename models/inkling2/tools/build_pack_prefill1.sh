set -e
export TMPDIR=/data/junda/work/qsmall/inkling/tmp
export INK_C=2048 INK_T=32 INK_CORES=1 ONLY=prefill
source /data/junda/work/qsmall/redesign/up_env.sh
cd /data/junda/work/qsmall/inkling
nice -n 10 /data/junda/work/npu-up/.venv/bin/python tools/build_inkling2_axmodel.py kernels_pack_pref1 > build_pack_prefill1.log 2>&1
echo $? > build_pack_prefill1.rc
