#!/usr/bin/env bash
# Apply the Qwen3.8-Flash-Next kernel source overlay onto an npu-codebase
# checkout at e1b5dce35b.
#
#   apply_overlay.sh <checkout>                 # r28/r53 modern kernels
#   apply_overlay.sh <checkout> --legacy-pre-gdn # legacy pre_gdn source tree
#
# The two modes are mutually exclusive because both provide different versions
# of sgl_kernel_axera/models/qwen38_fn/*.py.  Use two clean checkouts.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 <npu-codebase-checkout-dir> [--legacy-pre-gdn]" >&2
    exit 2
fi

MODE="modern"
if [ "${2:-}" = "--legacy-pre-gdn" ]; then
    MODE="legacy"
elif [ "$#" -eq 2 ]; then
    echo "error: unknown option ${2}" >&2
    exit 2
fi

TARGET=$(CDPATH= cd -- "$1" && pwd)
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$MODE" = "legacy" ]; then
    OVERLAY_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../overlay-legacy-pre-gdn" && pwd)
else
    OVERLAY_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../overlay" && pwd)
fi
EXPECTED_BASE="e1b5dce35ba34ac01a2d1557b834e0371fba698c"

if [ ! -d "$TARGET/sgl-kernel-axera" ] || [ ! -d "$TARGET/ax-kernels" ]; then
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
echo "Applied $COUNT Qwen3.8-Flash-Next $MODE overlay files onto $TARGET"
