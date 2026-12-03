#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh first}"
export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/concat_d_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$ROOT/build/packages/vendors/concat_d_custom/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
cmake -S tools -B tools/build -DCMAKE_BUILD_TYPE=Release
cmake --build tools/build --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
python3 tools/gen_cases.py --suite "${SUITE:-full}" "$@"
python3 tools/verify_matrix.py --runner tools/build/aclnn_runner --backend npu --device "${DEVICE_ID:-0}" \
    ${REQUIRE_REFERENCE:+--require-reference}
