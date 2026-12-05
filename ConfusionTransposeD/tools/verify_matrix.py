#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from gen_cases import DTYPES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("artifacts/matrix"))
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    manifest = json.loads((args.cases / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for index, case in enumerate(manifest, 1):
        folder = args.cases / case["case"]
        output = folder / "output.bin"
        output.unlink(missing_ok=True)
        row = dict(case=case["case"], dtype=case["dtype"], tf=case["transpose_first"],
                   x_shape=str(case["x_shape"]), perm=str(case["perm"]), shape=str(case["shape"]),
                   out_shape=str(case["output"]), result="FAIL", bit_exact=False, max_abs_err="", detail="")
        try:
            process = subprocess.run([str(args.runner.resolve()), str(folder.resolve()), str(args.device)],
                                     text=True, capture_output=True, timeout=args.timeout)
            (folder / "npu_runner.log").write_text(process.stdout + process.stderr, encoding="utf-8")
            if process.returncode or "guard=PASS" not in process.stdout:
                raise RuntimeError(f"runner status={process.returncode}: {process.stdout} {process.stderr}")
            raw = output.read_bytes()
            golden = (folder / "golden.bin").read_bytes()
            if len(raw) != case["bytes"] or len(golden) != case["bytes"]:
                raise ValueError("output size mismatch")
            row["bit_exact"] = raw == golden
            dtype = DTYPES[case["dtype"]][0]
            if dtype.kind in "iu":
                logical = row["bit_exact"]
                row["max_abs_err"] = 0 if logical else "integer_mismatch"
            else:
                with np.errstate(invalid="ignore"):
                    actual = np.frombuffer(raw, dtype=dtype).astype(np.float64)
                    expected = np.frombuffer(golden, dtype=dtype).astype(np.float64)
                    close = np.isclose(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=True)
                logical = bool(np.all(close))
                finite = np.isfinite(actual) & np.isfinite(expected)
                row["max_abs_err"] = float(np.max(np.abs(actual[finite] - expected[finite]))) if np.any(finite) else 0
            # The official bfloat16 reference converts through float32/PyTorch,
            # which canonicalizes NaN payloads. The task grades floating types
            # by logical value, while integer equality remains bit exact.
            if logical:
                row["result"] = "PASS"
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            row["detail"] = str(error)
        rows.append(row)
        if row["result"] != "PASS" or index % 25 == 0:
            print(f"npu: {index}/{len(manifest)} {row['case']}: {row['result']}", flush=True)
    csv_path = args.cases / "results_npu.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failed = sum(row["result"] != "PASS" for row in rows)
    print(f"NPU {len(rows) - failed}/{len(rows)} PASS; csv={csv_path}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
