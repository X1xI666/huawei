#!/usr/bin/env python3
"""NumPy fallback with the same logical ordering as samples/reference.py."""

import numpy as np


def impl(x, perm, shape, transpose_first):
    perm = list(perm)
    shape = list(shape)
    if transpose_first:
        return np.transpose(x, perm).reshape(shape)
    return np.transpose(np.reshape(x, shape), perm)

