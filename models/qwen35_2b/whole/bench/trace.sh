#!/bin/sh
# trace.sh <plain|adapt|forced> <tag> <port>: one greedy 64-token completion.
set -u
R=/data/qiushui/mtp2b
MODE=$1; TAG=$2; PORT=$3
O=$R/out/$TAG
rm -rf "$O"
mkdir -p "$O"
export LD_LIBRARY_PATH=/opt/lib:$R/bin
export GGML_AXERA_PROF=0
case "$MODE" in
  plain)  KDIR=$R/kernels_plain; SPEC=""; ENVS="" ;;
  forced) KDIR=$R/kernels_mtp; SPEC="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy"; ENVS="LLAMA_SPEC_ADAPTIVE=0" ;;
  adapt)  KDIR=$R/kernels_mtp; SPEC="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy"; ENVS="LLAMA_SPEC_GATE_DEBUG=0 LLAMA_SPEC_STRUCT_EXTRA=翻译,译文,translate,列出,列表,list" ;;
  *) echo "bad mode $MODE"; exit 2 ;;
esac
export GGML_AXERA_KERNEL_DIR=$KDIR
env $ENVS "$R/bin/llama-server" -m "$R/gguf/qwen3.5-2b-q8_0.gguf" -ngl 99 -c 16384 -b 4096 -ub 4096 \
  -np 1 --cache-ram 0 --jinja --chat-template-file "$R/chat_template.jinja" \
  --reasoning off -lv 4 --host 127.0.0.1 --port "$PORT" $SPEC > "$O/server.log" 2>&1 &
SP=$!
cleanup() { kill -TERM "$SP" 2>/dev/null || true; wait "$SP" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
i=0
while [ $i -lt 300 ]; do
  wget -q -O /dev/null "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SP" 2>/dev/null || { echo SERVER_DIED; tail -60 "$O/server.log"; exit 1; }
  i=$((i+1)); sleep 1
done
[ $i -lt 300 ] || { echo HEALTH_TIMEOUT; exit 1; }
echo "HEALTH ${i}s"
wget -q -O "$O/tokenize.json" --header='Content-Type: application/json' --post-file="$R/out/req/tokenize.json" \
  "http://127.0.0.1:$PORT/tokenize" || echo WGET_FAIL_TOKENIZE
wget -q -O "$O/completion.json" --header='Content-Type: application/json' --post-file="$R/out/req/completion.json" \
  "http://127.0.0.1:$PORT/completion" || echo WGET_FAIL_COMPLETION
cleanup
trap - EXIT INT TERM
echo TRACE_DONE
