# SPDX-License-Identifier: Apache-2.0

"""The t-modified grid complex and the Upsilon invariant (Foldvari, arXiv:1903.05893).

For a grid state x the t-grading is gr_t(U^a x) = M(x) - t A(x) - a. The differential counts every
empty rectangle r from x to y with weight U^(t|X in r| + (2-t)|O in r|), and drops the t-grading by
one. Upsilon(t) is the largest t-grading of a non-torsion class of the homology. Everything is over
F2, with U a formal variable of real exponent; at a rational t the exponents are scaled to integers.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

from ...errors import TetradromeError
from .differential import _empty_rectangles
from .gradings import alexander, maslov

_MAX_STATES = 5040


def _rectangle_weights(grid, x):
    """For each empty rectangle out of ``x``: ``(target, |X in r|, |O in r|)``."""
    n = grid.n
    x_cells = {(r, grid.X[r]) for r in range(n)}
    o_cells = {(r, grid.O[r]) for r in range(n)}
    results = []
    for i in range(n):
        ci = x[i]
        for j in range(n):
            if i == j:
                continue
            height = (j - i) % n
            width = (x[j] - ci) % n
            open_rows = {(i + t) % n for t in range(1, height)}
            open_cols = {(ci + t) % n for t in range(1, width)}
            if any(x[k] in open_cols for k in open_rows):
                continue
            cell_rows = {(i + t) % n for t in range(height)}
            cell_cols = {(ci + t) % n for t in range(width)}
            x_in = sum(1 for mr, mc in x_cells if mr in cell_rows and mc in cell_cols)
            o_in = sum(1 for mr, mc in o_cells if mr in cell_rows and mc in cell_cols)
            y = list(x)
            y[i], y[j] = x[j], ci
            results.append((tuple(y), x_in, o_in))
    return results


class TModifiedComplex:
    """The t-modified grid complex at a rational ``t`` in [0, 2], over F2[U] with integer exponents.

    Generators are the grid states; ``differential[x]`` is ``{y: {exponent: 1}}`` with the exponent
    ``q (t |X in r| + (2-t) |O in r|)`` summed mod 2 over rectangles, where ``q`` clears ``t``.
    """

    def __init__(self, grid, t: Fraction):
        if not 0 <= t <= 2:
            raise ValueError("t must lie in [0, 2].")
        self.grid = grid
        self.t = Fraction(t)
        self.q = self.t.denominator
        p = self.t.numerator
        self.states = list(grid.generators())
        # Scaled grading q (M - t A) = q M - p A, an integer; U drops it by one unit per exponent.
        self.grading = {x: self.q * maslov(grid, x) - p * alexander(grid, x) for x in self.states}
        self.differential: dict = {}
        for x in self.states:
            row: dict = defaultdict(lambda: defaultdict(int))
            for y, x_in, o_in in _rectangle_weights(grid, x):
                exponent = p * x_in + (2 * self.q - p) * o_in
                row[y][exponent] += 1
            self.differential[x] = {y: {e: 1 for e, c in powers.items() if c % 2}
                                    for y, powers in row.items()
                                    if any(c % 2 for c in powers.values())}

    def d_squared_is_zero(self) -> bool:
        """Whether the t-modified differential squares to zero over F2[U]."""
        for x in self.states:
            total: dict = defaultdict(lambda: defaultdict(int))
            for y, y_powers in self.differential[x].items():
                for z, z_powers in self.differential[y].items():
                    for e1 in y_powers:
                        for e2 in z_powers:
                            total[z][e1 + e2] += 1
            for powers in total.values():
                if any(c % 2 for c in powers.values()):
                    return False
        return True


def _f2_rank(columns) -> int:
    """Rank over F2 of columns given as sets of row indices."""
    pivots: dict = {}
    rank = 0
    for col in columns:
        v = set(col)
        while v:
            lead = max(v)
            if lead in pivots:
                v ^= pivots[lead]
            else:
                pivots[lead] = v
                rank += 1
                break
    return rank


def upsilon_at(grid, t: Fraction, *, truncation: int | None = None) -> Fraction:
    """Upsilon(t) of the knot ``grid`` presents, for a rational t in [0, 2].

    Computed from the t-modified grid complex truncated at ``U^K``: Upsilon(t) is the largest
    t-grading of a non-torsion homology class, found as M + the top grading of the image of U^M on
    the homology (M = K // 2), which isolates the free part.
    """
    t = Fraction(t)
    if t > 1:
        t = 2 - t
    from math import factorial
    if factorial(grid.n) > _MAX_STATES:
        raise TetradromeError(
            f"the {grid.n}x{grid.n} grid has {factorial(grid.n)} states; the grid route to Upsilon "
            f"is feasible only for small grids (up to {_MAX_STATES} states).")
    complex_ = TModifiedComplex(grid, t)
    q = complex_.q
    k = truncation or (grid.n + 4)
    m = k // 2
    # Generators of C / U^K: (state, power) with power in [0, K); grading G(state) - power.
    index: dict = {}
    grading: dict = {}
    for x in complex_.states:
        for a in range(k):
            index[(x, a)] = len(index)
            grading[(x, a)] = complex_.grading[x] - a
    # Boundary columns (one per generator): differential drops the scaled grading by q.
    boundary: dict = {}
    for x in complex_.states:
        for a in range(k):
            col = set()
            for y, powers in complex_.differential[x].items():
                for e in powers:
                    if a + e < k:
                        col ^= {index[(y, a + e)]}
            boundary[(x, a)] = col
    by_grade_gens: dict = defaultdict(list)
    for gen, g in grading.items():
        by_grade_gens[g].append(gen)

    def columns_at(grade):
        return [boundary[gen] for gen in by_grade_gens.get(grade, [])]

    # Cycles at each grade: kernel of the boundary restricted to that grade.
    def kernel_at(grade):
        gens = by_grade_gens.get(grade, [])
        basis = []
        pivots: dict = {}
        # Gaussian elimination tracking the combination that gives each column.
        combos = []
        for j, gen in enumerate(gens):
            v = set(boundary[gen])
            c = {j}
            while v:
                lead = max(v)
                if lead in pivots:
                    pv, pc = pivots[lead]
                    v ^= pv
                    c ^= pc
                else:
                    pivots[lead] = (v, c)
                    break
            else:
                basis.append(c)
        return gens, basis

    for grade in sorted(by_grade_gens, reverse=True):
        # The class survives U^m (non-torsion) iff U^m of a cycle at ``grade`` is not a boundary.
        gens_hi, cycles_hi = kernel_at(grade)
        if not cycles_hi:
            continue
        shifted = []
        for combo in cycles_hi:
            z = set()
            for j in combo:
                x, a = gens_hi[j]
                if a + m < k:
                    z ^= {index[(x, a + m)]}
            shifted.append(z)
        boundaries = columns_at(grade - m + q)
        base_rank = _f2_rank(boundaries)
        if _f2_rank(boundaries + shifted) > base_rank:
            return Fraction(grade, q)
    raise ValueError("no non-torsion class found; raise the truncation.")
