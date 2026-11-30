set -u
cd /data/junda/work/qsmall/inkling
timeout -s TERM 150 bash tools/board.sh 'KERNELS=/root/inkling/kernels1 /root/inkling/run_txt.sh "hello" 8'
echo "rc=$?"
