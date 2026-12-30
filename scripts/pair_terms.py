"""Pair likelihood arithmetic, with an optional locally built Blood library."""
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np


@lru_cache(maxsize=1)
def _library():
    import ctypes as c
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    path = Path(__file__).resolve().parents[1] / 'pairmath' / ('pairmath' + suffix)
    if not path.is_file():
        raise RuntimeError(f'Build the local Blood library at {path} first')
    lib = c.CDLL(str(path))
    buf = [c.POINTER(c.c_double), c.c_size_t]
    lib.pair_terms.argtypes = buf + buf + [c.c_double] + buf + buf
    lib.pair_terms.restype = c.c_uint8
    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = c.c_int32
    return lib


def terms(z, r, s):
    """Compute determinant and quadratic term for an already validated block."""
    backend = os.environ.get('BEATRICE_PAIRS', 'numpy')
    if backend not in ('numpy', 'blood'):
        raise ValueError('BEATRICE_PAIRS must be numpy or blood')
    # NumPy can round 1 + s at the scalar's own precision before multiplying
    # by a float64 array. The native ABI only implements binary64 arithmetic.
    if backend == 'numpy' or type(s) not in (float, np.float64):
        d = 1 + s
        off = s * r
        det = (d - off) * (d + off)
        return det, s * (d * np.add.outer(z*z, z*z) - 2 * off * np.outer(z, z)) / det

    import ctypes as c
    z = np.require(z, dtype=np.float64, requirements=['C', 'ALIGNED'])
    r = np.require(r, dtype=np.float64, requirements=['C', 'ALIGNED'])
    if z.ndim != 1 or not z.size or r.shape != (z.size, z.size):
        raise ValueError('invalid pair dimensions')
    # Separate arrays guarantee exclusive access to both mutable output slices.
    det, quad = np.empty_like(r), np.empty_like(r)

    def buf(x):
        return x.ctypes.data_as(c.POINTER(c.c_double)), x.size

    lib = _library()
    ok = lib.pair_terms(*buf(z), *buf(r), s, *buf(det), *buf(quad))
    if lib.blood_last_trap_code() or ok != 1:
        raise ArithmeticError('Blood refused the pair calculation')
    return det, quad
