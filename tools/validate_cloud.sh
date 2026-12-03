#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p artifacts/logs
bash tools/probe_env.sh 2>&1 | tee artifacts/logs/environment.log
python3 tools/static_check.py 2>&1 | tee artifacts/logs/static.log
bash build.sh -j8 2>&1 | tee artifacts/logs/build.log
DEVICE_ID="${DEVICE_ID:-0}" bash build.sh -j8 -e 2>&1 | tee artifacts/logs/example.log
bash build.sh -j8 -u 2>&1 | tee artifacts/logs/ut.log
bash tools/run_matrix.sh 2>&1 | tee artifacts/logs/matrix.log
python3 tools/bench.py --device "${DEVICE_ID:-0}" 2>&1 | tee artifacts/logs/bench.log
echo 'Cloud commands completed. Review actual NPU CSVs and msprof before claiming acceptance.'
