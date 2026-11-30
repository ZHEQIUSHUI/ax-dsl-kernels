set -e
export TMPDIR=/data/junda/work/qsmall/inkling/tmp
export INK_C=2048 INK_CORES=1 ONLY=decode INK_DEBUG=1
source /data/junda/work/qsmall/redesign/up_env.sh
cd /data/junda/work/qsmall/inkling
nice -n 10 /data/junda/work/npu-up/.venv/bin/python tools/build_inkling2_axmodel.py kernels_pack1_dbg > build_pack_decode1_dbg.log 2>&1
echo $? > build_pack_decode1_dbg.rc
