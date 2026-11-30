set -e
export TMPDIR=/data/junda/work/qsmall/inkling/tmp
export INK_C=2048 INK_CORES=4 ONLY=decode
source /data/junda/work/qsmall/redesign/up_env.sh
cd /data/junda/work/qsmall/inkling
: > build_pack_decode.rc
nice -n 10 /data/junda/work/npu-up/.venv/bin/python tools/build_inkling2_axmodel.py kernels_pack > build_pack_decode.log 2>&1
echo $? > build_pack_decode.rc
