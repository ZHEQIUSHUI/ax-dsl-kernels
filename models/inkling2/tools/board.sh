#!/bin/bash
# board.sh <command-string>: run one job on the Inkling board. The job runs under /data/qiushui/lockrun.sh (one NPU
# job at a time); the four core registers are read before and after and must be 0xF, and top_detail must not gain
# TIMEOUT/ERROR lines. Any violation stops the board work (the caller gets exit 3).
set -u
IP=${BOARD_IP:-10.126.35.184}
SSH="sshpass -p 123456 ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=15 root@$IP"
REGS="0x392002ac 0x3d2002ac 0x412002ac 0x452002ac"
CMD=${1:?usage: board.sh "<command>"}
check() {
    local tag=$1 out
    out=$($SSH "for a in $REGS; do printf '%s ' \$a; devmem \$a 32; done" 2>&1)
    echo "[cores $tag] $(echo "$out" | tr '\n' ' ')"
    if echo "$out" | grep -qv "0x0000000F$"; then
        echo "board.sh: core register not 0xF ($tag) - stopping" >&2
        return 3
    fi
    local bad
    bad=$($SSH "grep -cE 'TIMEOUT|ERROR' /proc/ax_proc/npu/top_detail 2>/dev/null || true")
    echo "[top_detail $tag] TIMEOUT/ERROR lines: ${bad:-0}"
    if [ "${bad:-0}" != "0" ]; then
        echo "board.sh: top_detail reports TIMEOUT/ERROR ($tag) - stopping" >&2
        return 3
    fi
}
check before || exit 3
$SSH "cat > /root/inkling/job.sh" <<EOF
$CMD
EOF
$SSH "/data/qiushui/lockrun.sh inkling sh /root/inkling/job.sh"
rc=$?
echo "[job rc=$rc]"
check after || exit 3
exit $rc
