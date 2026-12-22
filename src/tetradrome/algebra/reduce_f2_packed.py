# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Packed F2 rank reducers."""
from __future__ import annotations

from array import array


def pack_columns(columns) -> tuple[array, array]:
    """Columns given as iterables of row indices, as CSC buffers ``(indices, indptr)``."""
    indices = array("i")
    indptr = array("i", [0])
    for col in columns:
        for r in col:
            indices.append(int(r))
        indptr.append(len(indices))
    return indices, indptr


def f2_rank_bitint(csc: tuple[array, array]) -> int:
    """GF(2) rank with each column packed into a Python int bit-vector."""
    indices, indptr = csc
    pivots: dict[int, int] = {}
    rank = 0
    for j in range(len(indptr) - 1):
        v = 0
        for r in indices[indptr[j]:indptr[j + 1]]:
            v |= 1 << r
        while v:
            lead = v.bit_length() - 1
            piv = pivots.get(lead)
            if piv is None:
                pivots[lead] = v
                rank += 1
                break
            v ^= piv
    return rank


def _pack_csc(indices: array, indptr: array, nrows: int, xp):
    """Pack CSC columns into an (n_cols, n_words) uint64 array over array module `xp`."""
    import numpy as np

    nwords = max(1, (nrows + 63) // 64)
    ptr = np.frombuffer(indptr, dtype=np.int32)
    ncols = ptr.shape[0] - 1
    if ncols <= 0:
        return xp.zeros((0, nwords), dtype=xp.uint64)
    host = np.zeros((ncols, nwords), dtype=np.uint64)
    idx = np.frombuffer(indices, dtype=np.int32)
    if idx.shape[0]:
        idx64 = idx.astype(np.int64)
        col_of = np.repeat(np.arange(ncols, dtype=np.int64), np.diff(ptr.astype(np.int64)))
        np.bitwise_or.at(
            host, (col_of, idx64 >> 6), np.uint64(1) << (idx64 & np.int64(63)).astype(np.uint64)
        )
    return xp.asarray(host)


def _leading_row(v, xp) -> int:
    """Highest set bit of a packed column `v` (a 1-D uint64 array), or -1 if zero."""
    nz = xp.nonzero(v)[0]
    if nz.size == 0:
        return -1
    top = int(nz[-1])
    return top * 64 + (int(v[top]).bit_length() - 1)


def f2_rank_words(csc: tuple[array, array], nrows: int, xp) -> int:
    """GF(2) rank on uint64 words over array module `xp` (numpy or cupy)."""
    indices, indptr = csc
    mat = _pack_csc(indices, indptr, nrows, xp)
    pivots: dict[int, object] = {}
    rank = 0
    for k in range(mat.shape[0]):
        v = mat[k].copy()
        while True:
            lead = _leading_row(v, xp)
            if lead < 0:
                break
            piv = pivots.get(lead)
            if piv is None:
                pivots[lead] = v
                rank += 1
                break
            v = xp.bitwise_xor(v, piv)
    return rank


def f2_rank_dense(csc: tuple[array, array], nrows: int, xp) -> int:
    """GF(2) rank by vectorized dense row reduction over array module `xp`."""
    import numpy as np

    indices, indptr = csc
    ptr = np.frombuffer(indptr, dtype=np.int32)
    ncols = ptr.shape[0] - 1
    if ncols <= 0 or nrows == 0:
        return 0
    host = np.zeros((nrows, ncols), dtype=np.uint8)
    idx = np.frombuffer(indices, dtype=np.int32)
    if idx.shape[0]:
        col_of = np.repeat(np.arange(ncols, dtype=np.int64), np.diff(ptr.astype(np.int64)))
        host[idx.astype(np.int64), col_of] = 1
    mat = xp.asarray(host)
    rank = 0
    prow = 0
    for c in range(ncols):
        nz = xp.nonzero(mat[prow:, c])[0]
        if nz.size == 0:
            continue
        r = int(prow + nz[0])
        if r != prow:
            mat[[r, prow]] = mat[[prow, r]]
        col_bits = mat[:, c].copy()
        col_bits[prow] = 0
        rows = xp.nonzero(col_bits)[0]
        if rows.size:
            mat[rows] ^= mat[prow]
        rank += 1
        prow += 1
        if prow >= nrows:
            break
    return rank
