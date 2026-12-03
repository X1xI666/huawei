#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p tools/build
"${CXX:-c++}" -std=c++11 -O2 -Wall -Wextra tests/portable/schedule_compat.cpp -o tools/build/schedule_compat
tools/build/schedule_compat
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Itests/portable tools/portable_runner.cpp -o tools/build/portable_runner
tools/build/portable_runner --self-test
python3 tools/gen_cases.py --suite "${SUITE:-full}"
python3 tools/verify_matrix.py --runner tools/build/portable_runner --backend portable ${REQUIRE_REFERENCE:+--require-reference}
python3 tools/verify_matrix.py --runner tools/build/portable_runner --backend portable --misalign ${REQUIRE_REFERENCE:+--require-reference}
python3 tools/verify_matrix.py --runner tools/build/portable_runner --backend portable --legacy-list-size ${REQUIRE_REFERENCE:+--require-reference}
