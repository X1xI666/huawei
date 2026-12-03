#!/usr/bin/env bash
set -uo pipefail
echo "=== OS / CANN / NPU ==="
uname -a
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
if command -v npu-smi >/dev/null; then npu-smi info | head -20; else echo 'npu-smi: unavailable'; fi
if [[ -n "${ASCEND_HOME_PATH:-}" && -d "$ASCEND_HOME_PATH" ]]; then
    ls "$ASCEND_HOME_PATH" | head
    find "$ASCEND_HOME_PATH" -maxdepth 4 -name version.info -exec head -8 {} \; 2>/dev/null | head -40
    echo "=== Dynamic input interface ==="
    find -L "$ASCEND_HOME_PATH" -name kernel_operator_list_tensor_intf.h 2>/dev/null | head
else
    echo 'CANN environment missing; source /usr/local/Ascend/ascend-toolkit/set_env.sh'
    exit 2
fi
echo "=== Host tools ==="
cmake --version | head -1
python3 -c 'import sys,numpy,ml_dtypes; print(sys.version); print("numpy",numpy.__version__,"ml_dtypes",ml_dtypes.__version__)'
echo "GTEST_SOURCE_DIR=${GTEST_SOURCE_DIR:-<unset>}"
echo "NLOHMANN_JSON_INCLUDE_DIR=${NLOHMANN_JSON_INCLUDE_DIR:-<unset>}"
