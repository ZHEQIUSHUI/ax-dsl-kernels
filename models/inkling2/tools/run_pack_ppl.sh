set -u
cd /data/junda/work/qsmall/inkling
timeout -s TERM 1800 bash tools/board.sh 'KERNELS=/root/inkling/kernels_pack /root/inkling/run_txt.sh -p'
echo "rc=$?"
