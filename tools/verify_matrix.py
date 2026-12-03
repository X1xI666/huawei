#!/usr/bin/env python3
"""Run a compiled backend, require sentinels, compare integers without float casts."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from gen_cases import DTYPES


def reference_module():
    path = Path(__file__).resolve().parents[1] / 'samples' / 'reference.py'
    try:
        spec = importlib.util.spec_from_file_location('concatd_reference', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, ''
    except ImportError as error:
        return None, str(error)


def compare(actual, expected, dtype):
    if dtype.kind in 'iu':
        return bool(np.array_equal(actual, expected)), 0 if np.array_equal(actual, expected) else 'integer_mismatch'
    with np.errstate(invalid='ignore', over='ignore'):
        a, b = actual.astype(np.float64), expected.astype(np.float64)
        close = np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True)
        finite = np.isfinite(a) & np.isfinite(b)
        error = float(np.max(np.abs(a[finite] - b[finite]))) if np.any(finite) else 0.
    return bool(np.all(close)), error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', type=Path, default=Path('artifacts/matrix'))
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--backend', choices=['portable', 'npu'], required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--misalign', action='store_true', help='Portable only: misalign GM base by one element')
    parser.add_argument('--legacy-list-size', action='store_true', help='Portable only: emulate SDK returning list size 1')
    parser.add_argument('--require-reference', action='store_true')
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    if (args.misalign or args.legacy_list_size) and args.backend != 'portable':
        parser.error('--misalign and --legacy-list-size are portable-only')
    reference, ref_error = reference_module()
    manifest = json.loads((args.cases / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for idx, c in enumerate(manifest):
        folder = args.cases / c['case']
        dtype = DTYPES[c['dtype']][0]
        output_file = folder / 'output.bin'
        output_file.unlink(missing_ok=True)  # Never accept stale output from an earlier backend.
        row = dict(case=c['case'], backend=args.backend, dtype=c['dtype'], shape=str(c['shapes']),
                   dim=c['axis'], n=c['n'], bytes=c['bytes'], result='FAIL', reference='SKIP',
                   bit_exact=False, max_abs_err='', detail='')
        cmd = [str(args.runner.resolve()), str(folder.resolve())]
        if args.backend == 'npu':
            cmd.append(str(args.device))
        elif args.misalign:
            cmd.append('misalign')
        if args.legacy_list_size:
            cmd.append('--legacy-list-size')
        try:
            process = subprocess.run(cmd, text=True, capture_output=True, timeout=args.timeout)
            (folder / f'{args.backend}_runner.log').write_text(process.stdout + process.stderr, encoding='utf-8')
            if process.returncode or 'guard=PASS' not in process.stdout:
                raise RuntimeError(f'runner status={process.returncode}: {process.stdout} {process.stderr}')
            raw = output_file.read_bytes()
            if len(raw) != c['bytes']:
                raise ValueError('Output size mismatch')
            actual = np.frombuffer(raw, dtype=dtype).reshape(c['output'])
            inputs = [np.frombuffer((folder / f'input_{i}.bin').read_bytes(), dtype=dtype).copy().reshape(shape)
                      for i, shape in enumerate(c['shapes'])]
            golden = np.concatenate(inputs, axis=c['axis'])
            logical, row['max_abs_err'] = compare(actual, golden, dtype)
            row['bit_exact'] = raw == golden.tobytes()
            ref_ok = True
            if reference is not None:
                try:
                    expected = reference.impl(inputs, c['axis'])
                    ref_ok, _ = compare(actual, expected, dtype)
                    row['reference'] = 'PASS' if ref_ok else 'FAIL'
                except (RuntimeError, TypeError, NotImplementedError) as error:
                    row['reference'] = 'UNSUPPORTED'
                    row['detail'] = str(error)
                    ref_ok = not args.require_reference
            else:
                row['detail'] = ref_error
                ref_ok = not args.require_reference
            if logical and row['bit_exact'] and ref_ok:
                row['result'] = 'PASS'
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            row['detail'] = str(error)
        rows.append(row)
        if row['result'] != 'PASS' or (idx + 1) % 100 == 0:
            print(f'{args.backend}: {idx + 1}/{len(manifest)} {row["case"]}: {row["result"]}', flush=True)
    suffix = ('_misalign' if args.misalign else '') + ('_legacy_list' if args.legacy_list_size else '')
    csv_path = args.cases / f'results_{args.backend}{suffix}.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if r['result'] != 'PASS']
    ref_counts = {v: sum(r['reference'] == v for r in rows) for v in ['PASS', 'FAIL', 'SKIP', 'UNSUPPORTED']}
    print(f'{args.backend.upper()} {len(rows) - len(failed)}/{len(rows)} PASS; reference={ref_counts}; csv={csv_path}')
    if args.backend == 'portable':
        print('Portable synchronous DMA model only; this is NOT CANN/NPU validation.')
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
