#!/usr/bin/env python3
from pathlib import Path
root = Path(__file__).resolve().parents[1]
required = [
    "op_host/ctc_loss_v2_infershape.cpp", "op_host/ctc_loss_v2_tiling.cpp",
    "op_kernel/ctc_loss_v2.cpp", "op_kernel/ctc_loss_v2.h",
    "op_kernel/ctc_loss_v2_tiling_data.h", "docs/design.md", "docs/selfcheck.md",
]
for name in required:
    p = root / name
    assert p.is_file() and p.stat().st_size > 0, name
for name in required[:5]:
    assert "TODO" not in (root / name).read_text(encoding="utf-8"), name
print("static-check: PASSED")
