# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The gradings on integer arrays, compiled by Numba."""
from __future__ import annotations

import importlib.util

from ...errors import BackendUnavailable

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_NUMBA = importlib.util.find_spec("numba") is not None

np = None
_kernel = None


def _gradings_block_impl(states, o_col, x_col, n, components):
    """``(maslov, twice-alexander)`` per state; markers are given as 2 * column + 1.

    The second array is twice the Alexander grading, kept doubled so an even-component link's
    half-integer grading stays an exact integer; the Python callers halve it to the real value.
    """
    # The same for every state.
    sw_oo = 0
    sw_xx = 0
    for a in range(n):
        ra = 2 * a + 1
        for b in range(n):
            rb = 2 * b + 1
            if ra < rb and o_col[a] < o_col[b]:
                sw_oo += 1
            if ra < rb and x_col[a] < x_col[b]:
                sw_xx += 1

    count = states.shape[0]
    maslov = np.empty(count, dtype=np.int64)
    twice_alexander = np.empty(count, dtype=np.int64)
    for s in range(count):
        sw_gg = 0
        sw_go = 0
        sw_og = 0
        sw_gx = 0
        sw_xg = 0
        for i in range(n):
            gri = 2 * i
            gci = 2 * states[s, i]
            for m in range(n):
                grm = 2 * m
                gcm = 2 * states[s, m]
                if gri < grm and gci < gcm:
                    sw_gg += 1
                mr = 2 * m + 1
                oc = o_col[m]
                xc = x_col[m]
                if gri < mr and gci < oc:
                    sw_go += 1
                if gri < mr and gci < xc:
                    sw_gx += 1
                if mr < gri and oc < gci:
                    sw_og += 1
                if mr < gri and xc < gci:
                    sw_xg += 1
        m_o = sw_gg - sw_go - sw_og + sw_oo + 1
        m_x = sw_gg - sw_gx - sw_xg + sw_xx + 1
        maslov[s] = m_o
        twice_alexander[s] = m_o - m_x - (n - components)
    return maslov, twice_alexander


def _get_kernel():
    global _kernel
    if _kernel is None:
        if HAVE_NUMBA:
            import numba

            _kernel = numba.njit(cache=True)(_gradings_block_impl)
        else:
            _kernel = _gradings_block_impl
    return _kernel


def _component_count(o_markers, x_markers, n) -> int:
    """Link components the markers draw: loops traced from each O to its X and up to the next O."""
    row_of_o = {int(o_markers[r]): r for r in range(n)}
    seen: set = set()
    loops = 0
    for start in range(n):
        if start in seen:
            continue
        loops += 1
        r = start
        while r not in seen:
            seen.add(r)
            r = row_of_o[int(x_markers[r])]
    return loops


def maslov_alexander_block(states, o_markers, x_markers):
    """``(maslov, twice-alexander)`` arrays for a block of states; the second is doubled so an
    even-component link's half-integer grading stays an exact integer."""
    global np
    if np is None:
        if not HAVE_NUMPY:
            raise BackendUnavailable(
                "the jit gradings tier needs numpy (pip install the 'jit' or 'accel' "
                "extra); the pure-Python gradings in gradings.py need no numpy."
            )
        import numpy as np

    states_arr = np.ascontiguousarray(states, dtype=np.int64)
    n = states_arr.shape[1]
    o_col = np.empty(n, dtype=np.int64)
    x_col = np.empty(n, dtype=np.int64)
    for i in range(n):
        o_col[i] = 2 * int(o_markers[i]) + 1
        x_col[i] = 2 * int(x_markers[i]) + 1
    components = _component_count(o_markers, x_markers, n)
    return _get_kernel()(states_arr, o_col, x_col, n, components)
