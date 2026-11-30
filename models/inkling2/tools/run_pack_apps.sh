set -u
cd /data/junda/work/qsmall/inkling
timeout -s TERM 900 bash tools/board.sh 'INKLING2_DUMP_LOGITS=/root/inkling/logits4 KERNELS=/root/inkling/kernels_pack /root/inkling/run_txt.sh "hello, I have a problem" 0'
echo "rc=$?"
