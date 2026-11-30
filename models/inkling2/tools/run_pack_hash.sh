set -u
cd /data/junda/work/qsmall/inkling
timeout -s TERM 900 bash tools/board.sh 'INKLING2_PACK_HASH=1 INKLING2_DUMP_LOGITS=/root/inkling/logits KERNELS=/root/inkling/kernels_pack /root/inkling/run_txt.sh "hello, I have a problem" 6'
echo "rc=$?"
