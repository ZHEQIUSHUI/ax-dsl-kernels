set -e
export TMPDIR=/data/junda/work/qsmall/inkling/tmp
mkdir -p "$TMPDIR"
source /data/junda/work/qsmall/redesign/up_env.sh
cd /data/junda/work/qsmall/inkling
: > build_probes.rc
for n in 500 512 520; do
  PROBE_N=$n PROBE_CORES=1 PROBE_OUT=/data/junda/work/qsmall/inkling/io_probe /data/junda/work/npu-up/.venv/bin/python tools/io_probe.py > build_probe$n.log 2>&1
  echo "$n rc=$?" >> build_probes.rc
done
