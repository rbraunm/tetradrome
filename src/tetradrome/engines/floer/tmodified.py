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


def _reduce_over_u(states, grading, differential):
    """Cancel every U^0 arrow of a complex over F2[U], leaving a minimal one with positive-exponent
    arrows. Returns ``(grading, arrows)`` with ``arrows[x] = {y: set of exponents >= 1}``."""
    arrows = {x: {y: set(powers) for y, powers in differential[x].items()} for x in states}
    grading = dict(grading)
    alive = list(states)

    def a_unit():
        for x in alive:
            for y, powers in arrows[x].items():
                if 0 in powers:
                    return x, y
        return None

    def toggle(row, target, exponent):
        bucket = row.setdefault(target, set())
        if exponent in bucket:
            bucket.discard(exponent)
            if not bucket:
                del row[target]
        else:
            bucket.add(exponent)

    while (pair := a_unit()) is not None:
        x, y = pair
        out = [(z, e) for z, powers in arrows[x].items() if z != y for e in powers]
        for s in alive:
            if s in (x, y) or y not in arrows[s]:
                continue
            for a in list(arrows[s][y]):
                for z, b in out:
                    toggle(arrows[s], z, a + b)
        alive.remove(x)
        alive.remove(y)
        for gen in (x, y):
            arrows.pop(gen, None)
        for s in alive:
            arrows[s].pop(x, None)
            arrows[s].pop(y, None)
    return {x: grading[x] for x in alive}, {x: arrows[x] for x in alive}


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
    survivors, arrows = _reduce_over_u(complex_.states, complex_.grading, complex_.differential)
    # U-persistence on the small reduced complex: the free (non-torsion) part's top grading.
    gens = list(survivors)
    k = truncation or (len(gens) + 4)
    m = k // 2
    index = {(x, a): n for n, x in enumerate(gens) for a in range(k)}
    grading = {(x, a): survivors[x] - a for x in gens for a in range(k)}
    boundary = {}
    for x in gens:
        for a in range(k):
            col = set()
            for y, powers in arrows[x].items():
                for e in powers:
                    if a + e < k:
                        col ^= {index[(y, a + e)]}
            boundary[(x, a)] = col
    by_grade = defaultdict(list)
    for gen, g in grading.items():
        by_grade[g].append(gen)

    def columns_at(grade):
        return [boundary[gen] for gen in by_grade.get(grade, [])]

    def kernel_at(grade):
        members = by_grade.get(grade, [])
        pivots = {}
        basis = []
        for j, gen in enumerate(members):
            v = set(boundary[gen]); c = {j}
            while v:
                lead = max(v)
                if lead in pivots:
                    pv, pc = pivots[lead]; v ^= pv; c ^= pc
                else:
                    pivots[lead] = (v, c); break
            else:
                basis.append(c)
        return members, basis

    def rank(columns):
        pivots = []
        r = 0
        for col in columns:
            v = set(col)
            for pv in pivots:
                if v and max(v) == max(pv):
                    v ^= pv
            if v:
                pivots.append(v); r += 1
        return r

    for grade in sorted(by_grade, reverse=True):
        members, cycles = kernel_at(grade)
        if not cycles:
            continue
        shifted = []
        for combo in cycles:
            z = set()
            for j in combo:
                x, a = members[j]
                if a + m < k:
                    z ^= {index[(x, a + m)]}
            shifted.append(z)
        boundaries = columns_at(grade - m + q)
        base = rank(boundaries)
        if rank(boundaries + shifted) > base:
            return Fraction(grade, q)
    raise ValueError("no non-torsion class found; raise the truncation.")
