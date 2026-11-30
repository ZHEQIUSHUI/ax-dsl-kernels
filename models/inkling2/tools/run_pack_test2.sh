set -u
cd /data/junda/work/qsmall/inkling
timeout -s TERM 600 bash tools/board.sh 'KERNELS=/root/inkling/kernels_pack /root/inkling/run_txt.sh "hello, I have a problem" 6'
echo "rc=$?"
