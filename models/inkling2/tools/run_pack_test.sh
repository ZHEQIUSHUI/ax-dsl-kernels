set -u
cd /data/junda/work/qsmall/inkling
timeout -s TERM 420 bash tools/board.sh 'KERNELS=/root/inkling/kernels_pack /root/inkling/run_txt.sh "hello" 8'
echo "rc=$?"
