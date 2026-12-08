#!/bin/sh
# Run a command only after the four AX8860 cores report their idle value.
set -eu

for _ in $(seq 1 60); do
    idle=1
    for address in 0x392002ac 0x3d2002ac 0x412002ac 0x452002ac; do
        value=$(devmem "$address")
        if [ "$value" != "0x0000000F" ]; then
            idle=0
        fi
    done
    if [ "$idle" -eq 1 ]; then
        echo "board_idle_guard: cores idle"
        exec "$@"
    fi
    sleep 2
done

echo "board_idle_guard: cores did not become idle" >&2
exit 7
