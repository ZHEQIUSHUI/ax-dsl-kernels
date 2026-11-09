#!/bin/sh
# Four short 4k MTP runs, ABBA order. Invoke under lockrun.sh perf27d.
set -u
H=/data/qiushui/rel1109/27b
R=/data/qiushui/perf27d
REC="--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-penalty 1.0"
SPEC="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy"

run_one() {
    tag=$1
    K=$2
    P=$3
    export LD_LIBRARY_PATH=/opt/lib
    export GGML_AXERA_KERNEL_DIR=$K
    export LLAMA_SPEC_ADAPTIVE=0
    t0=$(cat /sys/class/thermal/thermal_zone0/temp)
    $H/bin/llama-server -m $H/qwen3.8-27b-mxfp4.gguf -ngl 99 \
        -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 $REC \
        --host 127.0.0.1 --port $P $SPEC > $R/$tag.server.log 2>&1 &
    sp=$!
    i=0
    while [ $i -lt 300 ]; do
        if wget -q -O - http://127.0.0.1:$P/health 2>/dev/null | grep -q ok; then break; fi
        kill -0 $sp 2>/dev/null || break
        i=$((i + 1))
        sleep 1
    done
    if [ $i -ge 300 ] || ! kill -0 $sp 2>/dev/null; then
        echo "B4K $tag SERVER_FAIL after ${i}s"
        kill -TERM $sp 2>/dev/null
        wait $sp 2>/dev/null
        return 1
    fi
    sed -e 's/"n_predict": *[0-9]*/"n_predict": 8/' \
        $H/bench_mtp4k.json > $R/$tag.warm.json
    wget -q -O $R/$tag.warm.out --header='Content-Type: application/json' \
        --post-file=$R/$tag.warm.json http://127.0.0.1:$P/completion
    sed -e 's/"n_predict": *[0-9]*/"n_predict": 64/' \
        $H/bench_mtp4k.json > $R/$tag.req.json
    wget -q -O $R/$tag.json --header='Content-Type: application/json' \
        --post-file=$R/$tag.req.json http://127.0.0.1:$P/completion
    rc=$?
    t1=$(cat /sys/class/thermal/thermal_zone0/temp)
    kill -TERM $sp 2>/dev/null
    wait $sp 2>/dev/null
    jget() { grep -o "\"$1\":[0-9.eE+-]*" $R/$tag.json | head -1 | cut -d: -f2; }
    printf 'B4K %s rc=%s prompt_n=%s prompt_ms=%s dtok=%s tok_s=%s draft_n=%s accepted=%s temp=%s->%s\n' \
        "$tag" "$rc" "$(jget prompt_n)" "$(jget prompt_ms)" "$(jget predicted_n)" \
        "$(jget predicted_per_second)" "$(jget draft_n)" "$(jget draft_n_accepted)" "$t0" "$t1"
    return $rc
}

run_one b4k_relA $H/kernels 8131 || exit $?
run_one b4k_candA $R/cand2/kernels 8131 || exit $?
run_one b4k_candB $R/cand2/kernels 8131 || exit $?
run_one b4k_relB $H/kernels 8131 || exit $?
