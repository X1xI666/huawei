#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = [
    "build.sh", "CMakeLists.txt", "op_host/CMakeLists.txt",
    "op_host/confusion_transpose_d_def.cpp", "op_kernel/CMakeLists.txt",
    "examples/test_aclnn_confusion_transpose_d.cpp", "samples/reference.py", "samples/case.json",
]
SOURCE = list((ROOT / "op_host").glob("*")) + list((ROOT / "op_kernel").glob("*"))
bad = []
for path in SOURCE:
    if not path.is_file():
        continue
    text = path.read_text(encoding="utf-8")
    if "TODO" in text:
        bad.append(f"TODO: {path.relative_to(ROOT)}")
    if path.parent.name == "op_kernel" and ("printf(" in text or "fprintf(" in text):
        bad.append(f"kernel log: {path.relative_to(ROOT)}")
if bad:
    raise SystemExit("\n".join(bad))
print("STATIC PASS: no TODO or kernel logging in host/kernel sources")
print("Protected files tracked for template comparison:")
for item in PROTECTED:
    print(" ", item)
