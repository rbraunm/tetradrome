# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The Rasmussen s-invariant, read off the quantum filtration on Lee homology."""
from __future__ import annotations

from ...algebra import rational_homology, rational_rank
from ...diagrams.model import PDCode
from .lee import lee_complex_graded


def rasmussen_s(pd: PDCode) -> int:
    """The Rasmussen s-invariant of the knot with diagram `pd`."""
    if not pd:
        return 0

    cx, qdeg = lee_complex_graded(pd)
    lee = rational_homology(cx)
    if lee != {0: 2}:
        raise RuntimeError(
            f"Lee homology is {lee}, not 2-dimensional in homological degree 0 -- the "
            f"s-invariant computation assumes a knot."
        )

    q0 = qdeg.get(0, [])
    d_minus = cx.differential(-1)            # columns C^(-1) -> C^0; rows index C^0
    d_zero = cx.differential(0)              # columns C^0 -> C^1; column pos indexes C^0
    rank_b = rational_rank(d_minus)

    def filt_dim(k: int) -> int:
        """dim F^k H^0, the part of Lee homology representable in quantum degree >= k."""
        n_ge = sum(1 for q in q0 if q >= k)
        z_columns = [col for col, q in zip(d_zero, q0) if q >= k]
        z_dim = n_ge - rational_rank(z_columns)
        b_low = [{r: c for r, c in col.items() if q0[r] < k} for col in d_minus]
        b_dim = rank_b - rational_rank(b_low)
        return z_dim - b_dim

    levels = sorted(set(q0))
    s_min = max(k for k in levels if filt_dim(k) == 2)
    s_max = max(k for k in levels if filt_dim(k) == 1)
    if s_max != s_min + 2:
        raise RuntimeError(
            f"Lee quantum filtration gap is {s_max - s_min}, expected 2 "
            f"(Rasmussen: the two generators sit at s-1 and s+1)."
        )
    return s_min + 1
