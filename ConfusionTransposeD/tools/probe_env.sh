#!/usr/bin/env bash
set -euo pipefail

echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
command -v ccec || true
command -v npu-smi || true
npu-smi info | head -12

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  echo "ASCEND_HOME_PATH is not set. Source the CANN 9.0.0 set_env.sh first." >&2
  exit 1
fi

include_root="$ASCEND_HOME_PATH/$(uname -m)-linux/include"
[[ -d "$include_root" ]] || include_root="$ASCEND_HOME_PATH/include"
echo "include_root=$include_root"
grep -Rns "struct DataCopyExtParams" "$include_root" 2>/dev/null | head -5 || true
grep -Rns "GetListInt" "$include_root" 2>/dev/null | head -5 || true

