#!/usr/bin/env python3
"""Device-event screening against built-in Cat; use msprof for kernel-duration acceptance."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

from gen_cases import write_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runner', type=Path, default=Path('tools/build/aclnn_runner'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/bench'))
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        ('float32', [[100003], [13]], 0),
        ('float16', [[1024, 1024], [1024, 1024]], 0),
        ('float32', [[32, 127, 1024], [32, 65, 1024]], 1),
        ('float32', [[100003, 1], [100003, 7], [100003, 13]], -1),
        ('float32', [[3], [5]], 0),
    ]
    rows = []
    for i, (dtype, shapes, axis) in enumerate(jobs):
        name = f'bench_{i}'
        meta = write_case(args.out, name, dtype, shapes, axis, 2322 + i)
        process = subprocess.run([str(args.runner.resolve()), str((args.out / name).resolve()),
                                  str(args.device), '--bench'], text=True, capture_output=True, timeout=300)
        (args.out / f'{name}.log').write_text(process.stdout + process.stderr, encoding='utf-8')
        match = re.search(r'BENCH custom_us=([\d.eE+-]+) builtin_cat_us=([\d.eE+-]+) speedup=([\d.eE+-]+)', process.stdout)
        if process.returncode or not match:
            raise RuntimeError(f'{name}: benchmark failed; see log')
        custom, builtin, speedup = map(float, match.groups())
        # Correctness is checked separately by the matrix; event timing is not a TBE backend proof.
        import numpy as np
        actual = np.frombuffer((args.out / name / 'output.bin').read_bytes(), dtype=np.uint8)
        golden = np.frombuffer((args.out / name / 'golden.bin').read_bytes(), dtype=np.uint8)
        if not np.array_equal(actual, golden):
            raise RuntimeError(f'{name}: custom result differs from NumPy')
        rows.append(dict(case=name, dtype=dtype, shape=str(shapes), axis=axis, bytes=meta['bytes'],
                         custom_event_us=custom, builtin_cat_event_us=builtin, speedup=speedup,
                         meets_event_095=speedup >= .95, tbe_backend_verified=False))
    with (args.out / 'performance.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote', args.out / 'performance.csv')
    print('Event measurements are screening data. Confirm TBE backend and kernel durations using msprof.')


if __name__ == '__main__':
    main()
