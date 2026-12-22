# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The grid differentials on integer arrays, compiled by Numba."""
from __future__ import annotations

import importlib.util

from ...errors import BackendUnavailable

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_NUMBA = importlib.util.find_spec("numba") is not None

np = None
_rect_valid = None  # bound before the kernel that calls it
_kernel = None


def _rect_valid_impl(states, s, a, b, n, marker_rows, marker_cols, marker_count):
    """Whether a toroidal rectangle holds no state point inside and no avoided marker."""
    corner_col = states[s, a]
    height = (b - a) % n
    width = (states[s, b] - corner_col) % n
    for t in range(1, height):
        row = (a + t) % n
        offset = (states[s, row] - corner_col) % n
        if offset >= 1 and offset <= width - 1:
            return False
    # An avoided marker counts when it lies in rows [a, a + height), columns [corner, corner + width).
    for m in range(marker_count):
        if ((marker_rows[m] - a) % n < height
                and (marker_cols[m] - corner_col) % n < width):
            return False
    return True


def _differential_pairs_impl(states, marker_rows, marker_cols, marker_count, n,
                             out_pairs, out_counts):
    """Per state, the row pairs ``i * n + j`` that exactly one empty rectangle joins."""
    count = states.shape[0]
    for s in range(count):
        written = 0
        for i in range(n):
            for j in range(i + 1, n):
                valid_ij = _rect_valid(states, s, i, j, n,
                                       marker_rows, marker_cols, marker_count)
                valid_ji = _rect_valid(states, s, j, i, n,
                                       marker_rows, marker_cols, marker_count)
                if valid_ij != valid_ji:
                    out_pairs[s, written] = i * n + j
                    written += 1
        out_counts[s] = written


def _bind():
    """Bind the helper first: the kernel refers to it as a module global."""
    global _rect_valid, _kernel
    if _kernel is None:
        if HAVE_NUMBA:
            import numba

            _rect_valid = numba.njit(cache=True)(_rect_valid_impl)
            _kernel = numba.njit(cache=True)(_differential_pairs_impl)
        else:
            _rect_valid = _rect_valid_impl
            _kernel = _differential_pairs_impl
    return _kernel


def differential_block(states, o_markers, x_markers):
    """``(out_pairs, out_counts)`` of the hat differential for a block of states."""
    return _pairs_block(states, (o_markers, x_markers))


def filtered_differential_block(states, o_markers):
    """``differential_block`` avoiding only the O markers."""
    return _pairs_block(states, (o_markers,))


def _pairs_block(states, marker_families):
    """Run the kernel avoiding every marker of ``marker_families``."""
    global np
    if np is None:
        if not HAVE_NUMPY:
            raise BackendUnavailable(
                "the jit differential tier needs numpy (pip install the 'jit' or 'accel' "
                "extra); the pure-Python differential in differential.py needs no numpy."
            )
        import numpy as np

    states_arr = np.ascontiguousarray(states, dtype=np.int64)
    n = states_arr.shape[1]
    marker_count = len(marker_families) * n
    marker_rows = np.empty(marker_count, dtype=np.int64)
    marker_cols = np.empty(marker_count, dtype=np.int64)
    for family, columns in enumerate(marker_families):
        for r in range(n):
            marker_rows[family * n + r] = r
            marker_cols[family * n + r] = int(columns[r])
    max_pairs = n * (n - 1) // 2
    out_pairs = np.empty((states_arr.shape[0], max_pairs), dtype=np.int64)
    out_counts = np.empty(states_arr.shape[0], dtype=np.int64)
    _bind()(states_arr, marker_rows, marker_cols, marker_count, n, out_pairs, out_counts)
    return out_pairs, out_counts


def differential_jit(grid, sigma) -> dict:
    """``differential`` for one state, by the block kernel."""
    global np
    if np is None:
        if not HAVE_NUMPY:
            raise BackendUnavailable(
                "the jit differential tier needs numpy (pip install the 'jit' or 'accel' "
                "extra); the pure-Python differential in differential.py needs no numpy."
            )
        import numpy as np

    n = len(sigma)
    out_pairs, out_counts = differential_block(np.array([sigma], dtype=np.int64),
                                               grid.O, grid.X)
    base = list(sigma)
    result: dict = {}
    for index in range(int(out_counts[0])):
        code = int(out_pairs[0, index])
        i, j = divmod(code, n)
        target = list(base)
        target[i], target[j] = base[j], base[i]
        result[tuple(target)] = 1
    return result


_rank_kernel = None


def _target_ranks_impl(states, out_pairs, out_counts, n, factorial, out_ranks):
    """Lexicographic ranks, by Lehmer code, of each state's transposed permutations."""
    count = states.shape[0]
    permutation = np.empty(n, dtype=np.int64)
    used = np.empty(n, dtype=np.int64)
    for s in range(count):
        written = out_counts[s]
        for slot in range(written):
            code = out_pairs[s, slot]
            i = code // n
            j = code % n
            for t in range(n):
                permutation[t] = states[s, t]
            swapped = permutation[i]
            permutation[i] = permutation[j]
            permutation[j] = swapped
            for t in range(n):
                used[t] = 0
            rank = 0
            for t in range(n):
                value = permutation[t]
                smaller_unused = 0
                for u in range(value):
                    if used[u] == 0:
                        smaller_unused += 1
                rank += smaller_unused * factorial[n - 1 - t]
                used[value] = 1
            out_ranks[s, slot] = rank


def _get_rank_kernel():
    global _rank_kernel
    if _rank_kernel is None:
        if HAVE_NUMBA:
            import numba

            _rank_kernel = numba.njit(cache=True)(_target_ranks_impl)
        else:
            _rank_kernel = _target_ranks_impl
    return _rank_kernel


def target_ranks_block(states, out_pairs, out_counts):
    """Lexicographic ranks of the differential targets, in ``out_pairs``'s shape."""
    global np
    if np is None:
        if not HAVE_NUMPY:
            raise BackendUnavailable(
                "the jit differential tier needs numpy (pip install the 'jit' or 'accel' "
                "extra); the pure-Python differential in differential.py needs no numpy."
            )
        import numpy as np

    states_arr = np.ascontiguousarray(states, dtype=np.int64)
    n = states_arr.shape[1]
    factorial = np.empty(n, dtype=np.int64)
    accumulator = 1
    for m in range(n):
        factorial[m] = accumulator
        accumulator *= m + 1
    out_ranks = np.empty_like(out_pairs)
    _get_rank_kernel()(states_arr, out_pairs, out_counts, n, factorial, out_ranks)
    return out_ranks


_unrank_kernel = None


def _unrank_impl(start, count, n, factorial, out_states):
    """The permutations ranked from ``start``, in the factorial number system."""
    available = np.empty(n, dtype=np.int64)
    for s in range(count):
        index = start + s
        for t in range(n):
            available[t] = t
        remaining = n
        position = 0
        for place in range(n - 1, -1, -1):
            factorial_place = factorial[place]
            choice = index // factorial_place
            index = index % factorial_place
            out_states[s, position] = available[choice]
            position += 1
            for t in range(choice, remaining - 1):
                available[t] = available[t + 1]
            remaining -= 1


def _get_unrank_kernel():
    global _unrank_kernel
    if _unrank_kernel is None:
        if HAVE_NUMBA:
            import numba

            _unrank_kernel = numba.njit(cache=True)(_unrank_impl)
        else:
            _unrank_kernel = _unrank_impl
    return _unrank_kernel


def unrank_block(start: int, stop: int, n: int):
    """The permutations ranked ``[start, stop)``, one per row."""
    global np
    if np is None:
        if not HAVE_NUMPY:
            raise BackendUnavailable(
                "the jit generation tier needs numpy (pip install the 'jit' or 'accel' extra); "
                "for a pure-Python complex without numpy use grid_complexes."
            )
        import numpy as np

    count = stop - start
    out_states = np.empty((max(count, 0), n), dtype=np.int64)
    if count <= 0:
        return out_states
    factorial = np.empty(n, dtype=np.int64)
    accumulator = 1
    for m in range(n):
        factorial[m] = accumulator
        accumulator *= m + 1
    _get_unrank_kernel()(start, count, n, factorial, out_states)
    return out_states
