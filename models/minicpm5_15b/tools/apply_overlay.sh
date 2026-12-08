#!/usr/bin/env bash
# Apply the models/minicpm5_15b/overlay tree onto an npu-codebase checkout at e1b5dce35b.
# Usage: apply_overlay.sh <npu-codebase-checkout-dir>
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 <npu-codebase-checkout-dir>" >&2
    exit 2
fi

TARGET=$(CDPATH= cd -- "$1" && pwd)
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OVERLAY_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../overlay" && pwd)
EXPECTED_BASE="e1b5dce35ba34ac01a2d1557b834e0371fba698c"

if [ ! -d "$TARGET/sgl-kernel-axera" ] || [ ! -d "$TARGET/ax-kernels" ] || [ ! -d "$TARGET/axnn" ]; then
    echo "error: $TARGET does not look like an npu-codebase checkout" >&2
    exit 1
fi

if git -C "$TARGET" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    HEAD_SHA=$(git -C "$TARGET" rev-parse HEAD)
    if [ "$HEAD_SHA" != "$EXPECTED_BASE" ]; then
        echo "warning: $TARGET HEAD is $HEAD_SHA (expected baseline $EXPECTED_BASE)" >&2
    fi
fi

(cd "$OVERLAY_DIR" && find . -type f | sort | while IFS= read -r rel; do
    rel="${rel#./}"
    mkdir -p "$TARGET/$(dirname "$rel")"
    cp -p "$OVERLAY_DIR/$rel" "$TARGET/$rel"
done)

COUNT=$(cd "$OVERLAY_DIR" && find . -type f | wc -l | tr -d ' ')
echo "Applied $COUNT MiniCPM5-15B-A2.5B overlay files onto $TARGET"
