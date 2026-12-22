# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Packed F2 rank compiled by Numba."""
from __future__ import annotations

import importlib.util

from ..errors import BackendUnavailable
from .reduce_f2_packed import _pack_csc

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_NUMBA = importlib.util.find_spec("numba") is not None

np = None
_reducer = None


def _f2_rank_packed_impl(mat, nwords):
    """GF(2) column rank of a packed (n_cols, nwords) uint64 matrix. njit-compatible."""
    n_cols = mat.shape[0]
    nbits = nwords * 64
    max_piv = n_cols if n_cols < nbits else nbits
    pivot_of_row = np.full(nbits, -1, dtype=np.int64)
    pivots = np.zeros((max_piv, nwords), dtype=np.uint64)
    v = np.zeros(nwords, dtype=np.uint64)
    one = np.uint64(1)
    rank = 0
    for k in range(n_cols):
        for w in range(nwords):
            v[w] = mat[k, w]
        while True:
            lead = -1
            for w in range(nwords - 1, -1, -1):
                if v[w] != 0:
                    word = v[w]
                    b = 63
                    while b >= 0:
                        if (word >> np.uint64(b)) & one:
                            break
                        b -= 1
                    lead = w * 64 + b
                    break
            if lead < 0:
                break
            p = pivot_of_row[lead]
            if p < 0:
                pivot_of_row[lead] = rank
                for w in range(nwords):
                    pivots[rank, w] = v[w]
                rank += 1
                break
            for w in range(nwords):
                v[w] = v[w] ^ pivots[p, w]
    return rank


def _get_reducer():
    """Bind the reducer once: numba-compiled if numba is present, else the plain impl."""
    global _reducer
    if _reducer is None:
        if HAVE_NUMBA:
            import numba

            _reducer = numba.njit(cache=True)(_f2_rank_packed_impl)
        else:
            _reducer = _f2_rank_packed_impl
    return _reducer


def f2_rank_jit(csc, nrows: int) -> int:
    """GF(2) rank via the (numba-compiled if available) packed reducer."""
    global np
    if np is None:
        if not HAVE_NUMPY:
            raise BackendUnavailable(
                "the jit/packed reducer needs numpy (pip install the 'jit' or 'accel' "
                "extra); the pure-Python 'reference' and 'bitint' backends need no numpy."
            )
        import numpy as np
    indices, indptr = csc
    mat = _pack_csc(indices, indptr, nrows, np)
    if mat.shape[0] == 0:
        return 0
    return int(_get_reducer()(mat, mat.shape[1]))
