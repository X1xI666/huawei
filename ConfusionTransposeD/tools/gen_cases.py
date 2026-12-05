#!/usr/bin/env python3
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {
    "float16": (np.dtype("float16"), 1), "float32": (np.dtype("float32"), 0),
    "bfloat16": (np.dtype(bfloat16), 27), "int8": (np.dtype("int8"), 2),
    "int16": (np.dtype("int16"), 6), "int32": (np.dtype("int32"), 3),
    "int64": (np.dtype("int64"), 9), "uint8": (np.dtype("uint8"), 4),
    "uint16": (np.dtype("uint16"), 7), "uint32": (np.dtype("uint32"), 8),
    "uint64": (np.dtype("uint64"), 10),
}


def reference_module():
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


def base_specs():
    return [
        ([2, 3, 4, 5], [0, 2, 1, 3], [2, 4, 3, 5], True, "official"),
        ([2, 3, 4, 5], [0, 2, 1, 3], [2, 4, 3, 5], False, "false_branch"),
        ([2, 3, 4, 5], [0, 2, 1, 3], [2, 12, 5], True, "merge_shape"),
        ([2, 3, 4, 5], [3, 2, 1, 0], [2, 3, 2, 2, 5], True, "split_shape"),
        ([2, 3, 4, 5], [3, 2, 1, 0], [2, 3, -1, 5], False, "infer_minus_one"),
        ([2, 1, 5], [1, 0, 2], [2, 1, 5], True, "size1_front"),
        ([2, 1, 5], [0, 2, 1], [2, 1, 5], False, "inner_one"),
        ([2, 5], [1, 0], [2, 5], True, "b1"),
        ([7, 5], [0, 1], [7, 5], True, "pure_copy"),
        ([7], [0], [-1], True, "rank1"),
        ([2, 3, 8], [1, 0, 2], [2, 3, 8], True, "aligned32"),
        ([2, 3, 5], [1, 0, 2], [2, 3, 5], True, "unaligned20"),
        ([1, 5, 7, 1, 3], [4, 1, 2, 0, 3], [1, 5, 7, 1, 3], True, "rank5"),
        ([2, 2, 2, 2, 2, 2, 2, 2], list(reversed(range(8))), [2] * 8, True, "rank8"),
        ([100003], [0], [100003], True, "prime"),
    ]


def specs(suite):
    yield from base_specs()
    if suite == "smoke":
        return
    rng = np.random.default_rng(2323)
    for rank in range(1, 6):
        for index in range(8):
            x_shape = [int(v) for v in rng.integers(1, 8, size=rank)]
            perm = [int(v) for v in rng.permutation(rank)]
            tf = bool(index % 2)
            if tf and index % 4 == 1:
                shape = [int(np.prod(x_shape))]
            elif not tf and index % 4 == 0:
                shape = [int(np.prod(x_shape))] + [1] * (rank - 1)
            else:
                shape = list(x_shape)
            yield x_shape, perm, shape, tf, f"random_r{rank}"


def values(shape, dtype, seed):
    count = int(np.prod(shape, dtype=object))
    rng = np.random.default_rng(seed)
    raw = np.frombuffer(rng.bytes(count * dtype.itemsize), dtype=dtype).copy().reshape(shape)
    if count and (dtype.kind == "f" or dtype == np.dtype(bfloat16)):
        special = np.asarray([0, -0.0, 1, -2, np.inf, -np.inf, np.nan], dtype=dtype)
        raw.flat[:min(count, special.size)] = special[:min(count, special.size)]
    return raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts/matrix"))
    parser.add_argument("--suite", choices=["smoke", "full"], default="full")
    args = parser.parse_args()
    reference = reference_module()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    number = 0
    for dtype_name, (dtype, acl_dtype) in DTYPES.items():
        for x_shape, perm, shape, tf, tag in specs(args.suite):
            case = f"{number:04d}_{dtype_name}_{tag}_{'t' if tf else 'f'}"
            folder = args.out / case
            folder.mkdir(parents=True, exist_ok=True)
            x = values(x_shape, dtype, 2323 + number)
            y = np.asarray(reference.impl(x, perm, shape, tf), dtype=dtype)
            (folder / "input.bin").write_bytes(x.tobytes())
            (folder / "golden.bin").write_bytes(y.tobytes())
            lines = [f"{acl_dtype} {dtype.itemsize} {len(x_shape)} {len(shape)} {int(tf)}",
                     " ".join(map(str, x_shape)), " ".join(map(str, perm)),
                     " ".join(map(str, shape)), " ".join(map(str, y.shape))]
            (folder / "descriptor.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            meta = dict(case=case, dtype=dtype_name, x_shape=x_shape, perm=perm, shape=shape,
                        transpose_first=tf, output=list(y.shape), bytes=y.nbytes, tag=tag,
                        result="PENDING")
            (folder / "case.json").write_text(json.dumps(meta), encoding="utf-8")
            manifest.append(meta)
            number += 1
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"GENERATED {len(manifest)} cases, {sum(x['bytes'] for x in manifest)} output bytes")


if __name__ == "__main__":
    main()
