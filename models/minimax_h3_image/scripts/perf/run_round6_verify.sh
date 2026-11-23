#!/bin/bash
set -euo pipefail

T=/data/junda/work/qsmall/h3perf
PY=$T/npu/.venv/bin/python
cd "$T"

$PY scripts/recheck_round6_cos.py
$PY scripts/summarize_round6_crun.py
$PY scripts/build_delivery_round6.py
$PY scripts/check_round6_delivery.py
$PY scripts/write_round6_delivery_docs.py
(cd deliver_round6 && sha256sum -c SHA256SUMS)
