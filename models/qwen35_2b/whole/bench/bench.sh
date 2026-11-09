#!/bin/sh
# Reproduce the README performance table on an AX8860 board.
#   sh bench.sh          plain release benchmark (short / chat / 4k / sampled)
#   sh bench.sh mtp      10-scene MTP benchmark (plain, adaptive, forced)
#   sh bench.sh ppl      perplexity gate (-ub 1 and -ub 4, plain and MTP kernels)
set -u
H=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/opt/lib}
G=${GGUF:-$H/qwen3.5-2b-q8_0.gguf}
PPL=${PPL:-$H/ppl_zh.txt}
KPLAIN=${KPLAIN:-$H/kernels}
KMTP=${KMTP:-$H/kernels_mtp}
BIN=$H/bin/llama-completion
BINPPL=$H/bin/llama-perplexity
SRV=$H/bin/llama-server
D=$H/bench-logs
mkdir -p "$D"
REC="--temp 1.0 --top-p 1.0 --top-k 20 --min-p 0 --presence-penalty 2.0 --repeat-penalty 1.0"
MAXCTX=16384
MTP_SCENES="1_code 2_translate 3_table 4_math 5_zh_essay 6_en_story 7_code_rec 8_zh_essay_rec 9_list 10_zh_explain"
CHAT_TEMPLATE=${CHAT_TEMPLATE:-$H/chat_template.jinja}


hot_mc() {
    max=0
    for f in /sys/class/thermal/thermal_zone*/temp; do
        [ -r "$f" ] || continue
        v=$(cat "$f" 2>/dev/null || printf 0)
        case "$v" in ''|*[!0-9]*) continue ;; esac
        [ "$v" -gt "$max" ] && max=$v
    done
    printf '%s\n' "$max"
}

show_mc() {
    printf '%s.%s' "$(( $1 / 1000 ))" "$(( ($1 % 1000) / 100 ))"
}

wait_cool() {
    start=$(date +%s)
    while :; do
        t=$(hot_mc)
        [ "$t" -lt 60000 ] && return 0
        now=$(date +%s)
        if [ $((now - start)) -ge 600 ]; then
            echo "TEMP_WAIT_GAVE_UP hottest=$(show_mc "$t")C waited_s=$((now - start))"
            return 0
        fi
        sleep 10
    done
}

extract() {
    line=$1; kind=$2
    case "$kind" in
        ms)  printf '%s\n' "$line" | sed -n 's/.*= *\([0-9][0-9.]*\) ms.*/\1/p' ;;
        tps) printf '%s\n' "$line" | sed -n 's/.*, *\([0-9][0-9.]*\) tokens per second.*/\1/p' ;;
        n)   printf '%s\n' "$line" | sed -n 's/.*ms \/ *\([0-9][0-9]*\) tokens.*/\1/p' ;;
    esac
}

run_case() {
    tag=$1; ctx=$2; prompt=$3; shift 3
    wait_cool
    before=$(hot_mc)
    log=$D/$tag.log
    start=$(date +%s)
    GGML_AXERA_KERNEL_DIR=$KPLAIN "$BIN" -m "$G" -ngl 99 -c "$ctx" -b 4096 -ub 4096 -f "$prompt" \
        -n 128 --seed 1234 -no-cnv --no-display-prompt "$@" > "$log" 2>&1
    rc=$?
    elapsed=$(( $(date +%s) - start ))
    after=$(hot_mc)
    pline=$(grep -a 'prompt eval time' "$log" | tail -1)
    eline=$(grep -a '       eval time' "$log" | tail -1)
    pms=$(extract "$pline" ms); [ -n "$pms" ] || pms=NA
    ptps=$(extract "$pline" tps); [ -n "$ptps" ] || ptps=NA
    ptok=$(extract "$pline" n); [ -n "$ptok" ] || ptok=NA
    dtps=$(extract "$eline" tps); [ -n "$dtps" ] || dtps=NA
    if grep -aq 'fused lm_head.topk sampling' "$log"; then
        only=topk
    elif grep -aq 'fused lm_head greedy sampling' "$log"; then
        only=combined
    else
        only=full
    fi
    printf 'RESULT tag=%-18s c=%-6s prompt=%-10s prompt_tokens=%-5s prompt_ms=%-9s prompt_tok_s=%-9s decode_tok_s=%-9s temp_before_c=%-5s temp_after_c=%-5s elapsed_s=%-4s sampling=%s rc=%s\n' \
        "$tag" "$ctx" "$(basename "$prompt")" "$ptok" "$pms" "$ptps" "$dtps" \
        "$(show_mc "$before")" "$(show_mc "$after")" "$elapsed" "$only" "$rc"
}

jnum() {
    sed -n "s/.*\"$1\": *\([0-9][0-9.]*\).*/\1/p" "$2" | head -1
}

run_health() {
    port=$1; sp=$2
    i=0
    while [ "$i" -lt 300 ]; do
        if wget -q -O - "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok; then return 0; fi
        kill -0 "$sp" 2>/dev/null || return 1
        i=$((i + 1)); sleep 1
    done
    return 1
}

run_mtp_mode() {
    mode=$1; port=$2; kdir=$3
    case "$mode" in
        plain)  spec=""; envext="" ;;
        adapt)  spec="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy"
                envext="LLAMA_SPEC_STRUCT_EXTRA=翻译,译文,translate,列出,列表,list" ;;
        forced) spec="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy"
                envext="LLAMA_SPEC_ADAPTIVE=0" ;;
    esac
    slog=$D/mtp.$mode.server.log
    rows=$D/mtp.$mode.rows
    : > "$rows"
    GGML_AXERA_KERNEL_DIR=$kdir env $envext "$SRV" -m "$G" -ngl 99 -c 16384 -b 4096 -ub 4096 \
        -np 1 --cache-ram 0 --jinja --chat-template-file "$CHAT_TEMPLATE" \
        --reasoning off --host 127.0.0.1 --port "$port" $spec > "$slog" 2>&1 &
    sp=$!
    if ! run_health "$port" "$sp"; then
        echo "MTP_${mode}_SERVER_FAIL"; tail -40 "$slog"
        kill -TERM "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
        return 1
    fi
    for s in $MTP_SCENES; do
        r=$D/mtp.$mode.$s.json
        wget -q -O "$r" --header='Content-Type: application/json' \
            --post-file="$H/scenes/$s.json" "http://127.0.0.1:$port/v1/chat/completions" || true
        ps=$(jnum predicted_per_second "$r"); [ -n "$ps" ] || ps=0
        pn=$(jnum predicted_n "$r");            [ -n "$pn" ] || pn=0
        pms=$(jnum predicted_ms "$r");          [ -n "$pms" ] || pms=0
        dn=$(jnum draft_n "$r");                [ -n "$dn" ] || dn=0
        da=$(jnum draft_n_accepted "$r");       [ -n "$da" ] || da=0
        if [ "$dn" -gt 0 ] && [ "$pn" -gt "$da" ]; then
            rounds=$((pn - da))
            # tok/round, accept rate, ms/round, all from the response's own timings
            tpr=$(awk -v n="$pn" -v r="$rounds" 'BEGIN{printf "%.3f", n/r}')
            acc=$(awk -v a="$da" -v n="$dn" 'BEGIN{printf "%.4f", a/n}')
            msr=$(awk -v t="$pms" -v r="$rounds" 'BEGIN{printf "%.2f", t/r}')
        else
            rounds=0; tpr=0; acc=0; msr=0
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$ps" "$acc" "$tpr" "$msr" "$pn" >> "$rows"
    done
    kill -TERM "$sp" 2>/dev/null
    wait "$sp" 2>/dev/null
    return 0
}

run_mtp_bench() {
    echo "BENCH_META package=$H"
    echo "BENCH_META mode=mtp scenes=$MTP_SCENES"
    echo "BENCH_META kernels_plain=$KPLAIN kernels_mtp=$KMTP"
    echo "BENCH_META kernels_mtp_md5=$(md5sum "$KMTP/manifest.json" 2>/dev/null | awk '{print $1}')"
    echo "BENCH_META completion_md5=$(md5sum "$SRV" 2>/dev/null | awk '{print $1}')"
    echo "BENCH_META bin_commit=$(cat "$H/BIN_COMMIT" 2>/dev/null | tr -d '\n')"
    run_mtp_mode plain  18130 "$KPLAIN" || return 1
    run_mtp_mode adapt  18131 "$KMTP"   || return 1
    run_mtp_mode forced 18132 "$KMTP"   || return 1
    echo "MTP_TABLE_BEGIN"
    echo '| scene | plain | adapt | forced | adapt/plain | forced/plain | adapt acc | adapt tok/round | adapt ms/round | forced acc | forced ms/round |'
    echo '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    awk -F'\t' '
        FILENAME == ARGV[1] { p[$1]=$2; a[$1]=$3; next }
        FILENAME == ARGV[2] { q[$1]=$2; aa[$1]=$3; at[$1]=$4; am[$1]=$5; next }
        FILENAME == ARGV[3] { f[$1]=$2; fa[$1]=$3; fm[$1]=$5; n[++k]=$1; next }
        END {
            for (i=1; i<=k; i++) {
                s=n[i]; label=s; sub(/^[0-9]+_/, "", label); gsub(/_/, " ", label)
                ap = p[s] > 0 ? q[s]/p[s] : 0
                fp = p[s] > 0 ? f[s]/p[s] : 0
                printf "| %s | %.2f | %.2f | %.2f | %.3f | %.3f | %s | %s | %s | %s | %s |\n", label, p[s], q[s], f[s], ap, fp, (aa[s] ? aa[s] : "dormant"), at[s], am[s], (fa[s] ? fa[s] : "dormant"), fm[s]
            }
        }' "$D/mtp.plain.rows" "$D/mtp.adapt.rows" "$D/mtp.forced.rows"
    echo "MTP_TABLE_END"
}

run_ppl() {
    [ -f "$PPL" ] || { echo "PPL_FILE_MISSING $PPL"; return 1; }
    echo "BENCH_META ppl=$PPL md5=$(md5sum "$PPL" | awk '{print $1}')"
    for k in plain mtp; do
        if [ "$k" = plain ]; then kdir=$KPLAIN; else kdir=$KMTP; fi
        for ub in 1 4; do
            log=$D/ppl.$k.ub$ub.log
            GGML_AXERA_KERNEL_DIR=$kdir "$BINPPL" -m "$G" -ngl 99 -c 512 --chunks 2 -b 512 -ub "$ub" \
                -f "$PPL" > "$log" 2>&1
            rc=$?
            ppl=$(grep -a 'Final estimate: PPL' "$log" | tail -1 | sed -n 's/.*PPL = *\([0-9][0-9.]*\).*/\1/p')
            [ -n "$ppl" ] || ppl=NA
            printf 'PPL_RESULT kernels=%-5s ub=%s ppl=%s rc=%s\n' "$k" "$ub" "$ppl" "$rc"
        done
    done
}

case "${1:-}" in
mtp) run_mtp_bench; exit $? ;;
ppl) run_ppl; exit $? ;;
esac

echo "BENCH_META package=$H"
echo "BENCH_META libax_engine_md5=$(md5sum /opt/lib/libax_engine.so 2>/dev/null | awk '{print $1}')"
echo "BENCH_META kernels_md5_md5=$(md5sum "$KPLAIN/kernels.md5" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META completion_md5=$(md5sum "$BIN" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META bin_commit=$(cat "$H/BIN_COMMIT" 2>/dev/null | tr -d '\n')"
echo "BENCH_META llama_version=$("$BIN" --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g')"
echo "BENCH_WARMUP one unmeasured 4k run, 8 tokens"
GGML_AXERA_KERNEL_DIR=$KPLAIN "$BIN" -m "$G" -ngl 99 -c 8192 -b 4096 -ub 4096 -f "$H/p4k.txt" \
    -n 8 --temp 0 -no-cnv --no-display-prompt > "$D/warmup.log" 2>&1
echo "BENCH_WARMUP rc=$?"

run_case short5_c8192    8192   "$H/p_short.txt"   --temp 0
run_case chat50_c8192    8192   "$H/p_chat50.txt"  --temp 0
run_case p4k_c8192       8192   "$H/p4k.txt"       --temp 0
run_case short5_cmax     "$MAXCTX" "$H/p_short.txt"  --temp 0
run_case chat50_cmax     "$MAXCTX" "$H/p_chat50.txt" --temp 0
run_case p4k_cmax        "$MAXCTX" "$H/p4k.txt"      --temp 0
run_case p4k_rec_c8192   8192   "$H/p4k.txt"       $REC

echo BENCH_DONE
