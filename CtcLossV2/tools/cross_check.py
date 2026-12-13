#!/usr/bin/env python3
"""Independent scalar model versus the supplied legacy reference."""
from pathlib import Path
import importlib.util
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("golden", ROOT / "samples" / "reference.py")
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)

def model(lp, targets, ilen, tlen, blank=0, zero_infinity=False, reduction="mean"):
    lp = np.asarray(lp, np.float32)
    targets = np.asarray(targets)
    if targets.ndim == 1:
        targets = targets.reshape(1, -1) if lp.shape[1] == 1 else targets.reshape(-1, 1)
    ilen, tlen = np.asarray(ilen), np.asarray(tlen)
    T, N, _ = lp.shape
    U = 2 * int(np.max(tlen)) + 1
    up = (U + 7) // 8 * 8
    out = np.zeros(N * T * U, np.float32)
    losses = np.zeros(N, np.float32)
    for n in range(N):
        ti, si = int(ilen[n]), int(tlen[n])
        if ti < si:
            losses[n] = 0 if zero_infinity else np.inf
            continue
        repeats, sinc, einc = golden._count_trace(si, targets[n], U)
        dst = np.full(up, -np.inf, np.float32)
        src = np.full(up, -np.inf, np.float32)
        dst[0] = lp[0, n, blank]
        ct = int(targets[n, 0])
        dst[1] = lp[0, n, ct if ct >= 0 else blank]
        start, end = (0 if repeats < ti - si else 1), 2
        written = {}
        for t in range(1, ti):
            src[:] = -np.inf
            remain = si + repeats - ti + t
            if remain >= 0: start += int(sinc[remain])
            loop = start
            if t <= si + repeats: end += int(einc[t - 1])
            if loop == 0:
                src[0] = dst[0] + lp[t, n, blank]
                loop = 1
            for s in range(loop, end):
                ct = blank if s % 2 == 0 else int(targets[n, s // 2])
                clp = lp[t, n, ct if ct >= 0 else 0]
                l3 = -np.inf
                if s % 2 and s != 1 and targets[n, s // 2] != targets[n, s // 2 - 1]:
                    l3 = dst[s - 2]
                src[s] = golden._logadd3(dst[s], dst[s - 1], l3) + clp
            written[t - 1] = dst[:U].copy()
            dst, src = src, dst
        written[ti - 1] = dst[:U].copy()
        for r, vals in written.items():
            off = n * T * up + r * U
            take = max(0, min(U, out.size - off))
            out[off:off + take] = vals[:take]
        losses[n] = golden._loss_from(dst[2 * si], dst[2 * si - 1] if si else -np.inf, zero_infinity)
    return losses, out.reshape(N, T, U)

def equal(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)

def main():
    rng = np.random.default_rng(2325)
    checked = 0
    for dtype in (np.int32, np.int64):
        for blank in (0, 1):
            for negative in (False, True):
                T, N, C, S = 10, 1, 5, 4
                lp = rng.uniform(-5, 0, (T, N, C)).astype(np.float32)
                target = np.array([[1, 1, 2, 3]], dtype=dtype)
                if negative: target[0, 2] = -1
                il = np.array([T], dtype=dtype)
                tl = np.array([S], dtype=dtype)
                for zi in (False, True):
                    got = model(lp, target, il, tl, blank, zi)
                    exp = golden.impl(lp, target, il, tl, blank, zi)
                    assert equal(got[0], exp[0]) and equal(got[1], exp[1])
                    checked += 1
    print(f"cross-check: {checked}/{checked} PASSED")

if __name__ == "__main__": main()
