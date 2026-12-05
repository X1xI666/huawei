#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SUITE=${1:-smoke}
DEVICE_ID=${DEVICE_ID:-0}
CASES="$ROOT/artifacts/$SUITE"
BUILD="$ROOT/tools/build"

if [[ "$SUITE" != "smoke" && "$SUITE" != "full" ]]; then
  echo "Usage: bash tools/run_matrix.sh [smoke|full]" >&2
  exit 2
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  echo "Please source the CANN 9.0.0 set_env.sh first." >&2
  exit 1
fi

python3 "$ROOT/tools/check_model.py"
python3 "$ROOT/tools/gen_cases.py" --suite "$SUITE" --out "$CASES"

OPP_ROOT="$ROOT/build/packages/vendors/confusion_transpose_d_custom"
if [[ ! -d "$OPP_ROOT" ]]; then
  echo "Operator package not found. Run: bash build.sh -j8" >&2
  exit 1
fi

cmake -S "$ROOT/tools" -B "$BUILD" -DOPP_ROOT="$OPP_ROOT" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j8
export ASCEND_CUSTOM_OPP_PATH="$OPP_ROOT${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$OPP_ROOT/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
python3 "$ROOT/tools/verify_matrix.py" --cases "$CASES" --runner "$BUILD/aclnn_runner" --device "$DEVICE_ID"

