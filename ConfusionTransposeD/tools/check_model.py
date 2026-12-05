#!/usr/bin/env python3
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAX_AXIS = 8


def load_reference():
    try:
        spec = importlib.util.spec_from_file_location("ctd_reference", ROOT / "samples/reference.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        from reference_numpy import impl
        return type("NumpyReference", (), {"impl": staticmethod(impl)})


def resolve_shape(raw, numel):
    shape = list(raw)
    if shape.count(-1) > 1 or any(x < -1 for x in shape):
        raise ValueError("invalid shape")
    known = 1
    for dim in shape:
        if dim != -1:
            known *= dim
    if -1 in shape:
        if known == 0 or numel % known:
            raise ValueError("shape is not divisible")
        shape[shape.index(-1)] = numel // known
    if np.prod(shape, dtype=np.int64) != numel:
        raise ValueError("numel mismatch")
    return shape


def make_plan(x_shape, perm, raw_shape, transpose_first):
    x_shape, perm = list(x_shape), list(perm)
    if len(perm) != len(x_shape) or len(perm) > MAX_AXIS or sorted(perm) != list(range(len(perm))):
        raise ValueError("invalid perm")
    shape = resolve_shape(raw_shape, int(np.prod(x_shape, dtype=np.int64)))
    if not transpose_first and len(shape) != len(perm):
        raise ValueError("false branch requires equal ranks")
    base = x_shape if transpose_first else shape
    stride = [1] * len(base)
    for i in range(len(base) - 2, -1, -1):
        stride[i] = stride[i + 1] * base[i + 1]
    dims = [base[i] for i in perm]
    strides = [stride[i] for i in perm]
    merged = []
    for dim, step in zip(dims, strides):
        if merged and merged[-1][1] == dim * step:
            merged[-1] = (merged[-1][0] * dim, step)
        else:
            merged.append((dim, step))
    contiguous = bool(merged) and merged[-1][1] == 1
    inner = merged[-1][0] if contiguous else 1
    axes = merged[:-1] if contiguous else merged
    total = int(np.prod(x_shape, dtype=np.int64))
    return {"shape": shape, "dims": dims, "strides": strides, "axes": axes,
            "inner": inner, "rows": total // inner,
            "pure": len(merged) <= 1 and (not merged or merged[0][1] == 1)}


def run_model(x, perm, shape, transpose_first):
    plan = make_plan(x.shape, perm, shape, transpose_first)
    src = x.reshape(-1)
    out = np.empty(src.size, dtype=x.dtype)
    for row in range(plan["rows"]):
        remaining = row
        source = 0
        for size, stride in reversed(plan["axes"]):
            source += (remaining % size) * stride
            remaining //= size
        begin = row * plan["inner"]
        out[begin:begin + plan["inner"]] = src[source:source + plan["inner"]]
    out_shape = plan["shape"] if transpose_first else [plan["shape"][i] for i in perm]
    return out.reshape(out_shape), plan


DTYPES = [np.float16, np.float32, np.int8, np.int16, np.int32, np.int64,
          np.uint8, np.uint16, np.uint32, np.uint64]


def cases():
    base = [
        ((2, 3, 4, 5), (0, 2, 1, 3), (2, 4, 3, 5), True),
        ((2, 3, 4, 5), (0, 2, 1, 3), (2, 4, 3, 5), False),
        ((2, 3, 4, 5), (0, 2, 1, 3), (2, 12, 5), True),
        ((2, 3, 4, 5), (3, 2, 1, 0), (2, 3, 2, 2, 5), True),
        ((2, 3, 4, 5), (3, 2, 1, 0), (2, 3, -1, 5), False),
        ((2, 1, 5), (1, 0, 2), (2, 1, 5), True),
        ((2, 1, 5), (0, 2, 1), (2, 1, 5), False),
        ((7,), (0,), (-1,), True),
        ((1, 5, 7, 1, 3), (4, 1, 2, 0, 3), (1, 5, 7, 1, 3), True),
    ]
    for item in base:
        yield item
    rng = np.random.default_rng(2323)
    for rank in range(1, 6):
        for _ in range(20):
            x_shape = tuple(int(v) for v in rng.integers(1, 7, size=rank))
            perm = tuple(int(v) for v in rng.permutation(rank))
            tf = bool(rng.integers(0, 2))
            if tf:
                shape = (int(np.prod(x_shape)),) if rng.integers(0, 2) else tuple(x_shape[i] for i in perm)
            else:
                shape = x_shape
            yield x_shape, perm, shape, tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    reference = load_reference()
    checked = 0
    paths = {0: 0, 1: 0, 2: 0, 3: 0}
    for x_shape, perm, shape, tf in cases():
        for dtype in DTYPES:
            size = int(np.prod(x_shape))
            x = np.arange(size, dtype=np.uint64).astype(dtype).reshape(x_shape)
            actual, plan = run_model(x, perm, shape, tf)
            expected = reference.impl(x, perm, shape, tf)
            if not np.array_equal(actual, expected):
                raise AssertionError((x_shape, perm, shape, tf, dtype, plan))
            row_bytes = plan["inner"] * np.dtype(dtype).itemsize
            path = 0 if plan["pure"] else (3 if plan["inner"] == 1 or row_bytes < 8 else
                                            (1 if row_bytes % 32 == 0 else 2))
            paths[path] += 1
            checked += 1
    invalid = [
        lambda: make_plan((2, 3), (0, 0), (2, 3), True),
        lambda: make_plan((2, 3), (0, 2), (2, 3), True),
        lambda: make_plan((2, 3), (0, 1), (2, -1, -1), True),
        lambda: make_plan((2, 3), (0, 1), (4, 2), False),
    ]
    for test in invalid:
        try:
            test()
        except ValueError:
            continue
        raise AssertionError("invalid input was accepted")
    result = {"checked": checked, "paths": paths, "invalid_rejected": len(invalid)}
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
