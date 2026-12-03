#!/usr/bin/env python3
"""Deterministic, bounded coverage matrix. Goldens come from NumPy, never the kernel model."""
import argparse
import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

DTYPES = {
    'float16': (np.dtype('float16'), 1), 'float32': (np.dtype('float32'), 0),
    'bfloat16': (np.dtype(bfloat16), 27), 'int8': (np.dtype('int8'), 2),
    'int16': (np.dtype('int16'), 6), 'int32': (np.dtype('int32'), 3),
    'int64': (np.dtype('int64'), 9), 'uint8': (np.dtype('uint8'), 4),
    'uint16': (np.dtype('uint16'), 7), 'uint32': (np.dtype('uint32'), 8),
    'uint64': (np.dtype('uint64'), 10),
}


def specs(suite='full', large=False):
    for dtype in DTYPES:
        for rank in range(1, 6):
            axes = list(dict.fromkeys((0, rank - 1, rank // 2, -1, -rank)))
            for axis in axes:
                counts = (1, 2, 3, 8, 129) if suite == 'full' else (2,)
                for n in counts:
                    actual_axis = axis % rank
                    shapes = []
                    for i in range(n):
                        shape = [2] * rank
                        shape[actual_axis] = (1, 7, 13, 33)[i % 4]
                        if i % 11 == 3:
                            shape[actual_axis] = 0
                        shapes.append(shape)
                    yield dtype, shapes, axis, 'matrix'
        for shapes, axis, tag in [
            ([[3], [5]], 0, 'official_shape'),
            ([[100003], [13]], -1, 'prime_tail'),
            ([[7, 1024], [13, 1024]], 0, 'large_aligned'),
            ([[33, 1], [33, 7], [33, 13]], -1, 'small_rows'),
            ([[7, 0, 13], [7, 0, 13]], 1, 'empty_axis'),
            ([[0, 7], [0, 13]], 1, 'empty_outer'),
            ([[7, 3, 0], [7, 5, 0]], 1, 'empty_inner'),
            ([[1]], 0, 'single_element'),
            ([[1, 1]] * 129, -1, 'many_small_inputs'),
        ]:
            yield dtype, shapes, axis, tag
    if large:
        yield 'uint64', [[268435457], [13]], 0, 'over_2GiB_requires_large_memory'


def values(shape, dtype, rng):
    count = int(np.prod(shape, dtype=object))
    # Full-width random bits exercise high uint64 values, subnormals and NaN payloads.
    a = np.frombuffer(rng.bytes(count * dtype.itemsize), dtype=dtype).copy().reshape(shape)
    if count and (dtype.kind == 'f' or dtype == np.dtype(bfloat16)):
        special = np.asarray([0., -0., 1., -2., np.inf, -np.inf, np.nan], dtype=dtype)
        a.flat[:min(count, 7)] = special[:min(count, 7)]
    elif count:
        limits = np.iinfo(dtype)
        a.flat[0] = limits.min
        a.flat[-1] = limits.max
    return a


def write_case(root, name, dtype_name, shapes, axis, seed):
    dtype, acl_dtype = DTYPES[dtype_name]
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arrays = [values(s, dtype, rng) for s in shapes]
    golden = np.concatenate(arrays, axis=axis)
    for i, a in enumerate(arrays):
        (folder / f'input_{i}.bin').write_bytes(a.tobytes())
    (folder / 'golden.bin').write_bytes(golden.tobytes())
    header = f'{acl_dtype} {dtype.itemsize} {len(shapes[0])} {len(shapes)} {axis}\n'
    dimensions = '\n'.join(' '.join(map(str, s)) for s in shapes)
    (folder / 'descriptor.txt').write_text(header + dimensions + '\n', encoding='utf-8')
    meta = dict(case=name, dtype=dtype_name, shapes=shapes, axis=axis, n=len(shapes),
                output=list(golden.shape), bytes=golden.nbytes, seed=seed)
    (folder / 'case.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('artifacts/matrix'))
    parser.add_argument('--suite', choices=['smoke', 'full'], default='full')
    parser.add_argument('--large', action='store_true', help='Opt in to >2GiB tensors; needs ample host/device memory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, (dtype, shapes, axis, tag) in enumerate(specs(args.suite, args.large)):
        name = f'{i:04d}_{dtype}_{tag}'
        cases.append(write_case(args.out, name, dtype, shapes, axis, seed=2322 + i))
    (args.out / 'manifest.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'GENERATED {len(cases)} cases, {sum(c["bytes"] for c in cases)} output bytes')


if __name__ == '__main__':
    main()
