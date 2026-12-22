# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Seifert matrices of braid closures and what they determine, in exact arithmetic."""
from __future__ import annotations

from fractions import Fraction

from ..algebra import integer_matrices
from ..algebra.integer_matrices import Matrix, hermite, identity, kernel, product, transpose
from ..diagrams import OrientedDiagram


def seifert_matrix_from_braid(braid) -> Matrix:
    """Seifert matrix of the canonical surface of a braid closure (Collins 2007)."""
    x = [int(v) for v in braid]
    if any(v == 0 for v in x):
        raise ValueError("Braid word entries must be nonzero.")
    n = len(x)

    # h[i]: the next crossing after i at the same braid position, or None.
    h: list[int | None] = [None] * n
    for i in range(n):
        for j in range(i + 1, n):
            if abs(x[j]) == abs(x[i]):
                h[i] = j
                break

    gens = [i for i in range(n) if h[i] is not None]
    g = len(gens)
    m = [[0] * g for _ in range(g)]

    # Each generator runs through crossings i and h[i].
    for a, i in enumerate(gens):
        si, sj = x[i], x[h[i]]  # type: ignore[index]
        if (si > 0) != (sj > 0):
            m[a][a] = 0
        elif si > 0:
            m[a][a] = -1
        else:
            m[a][a] = 1

    # Collins's five cases, with i < j.
    for a in range(g):
        for b in range(a + 1, g):
            i, j = gens[a], gens[b]
            hi, hj = h[i], h[j]
            if hi > hj:
                mij = mji = 0
            elif hi < j:
                mij = mji = 0
            elif hi == j:
                if x[j] > 0:
                    mij, mji = 0, 1
                else:
                    mij, mji = -1, 0
            else:
                d = abs(x[i]) - abs(x[j])
                if abs(d) > 1:
                    mij = mji = 0
                elif d == -1:
                    mij, mji = 1, 0
                elif d == 1:
                    mij, mji = 0, -1
                else:
                    mij = mji = 0
            m[a][b], m[b][a] = mij, mji

    return m


def seifert_matrix_from_pd(pd) -> Matrix:
    """Seifert matrix of the surface Seifert's algorithm makes from a reduced diagram.

    The Seifert circles cut the sphere into regions. Each region's bands and the discs beside it are
    a flat surface, with the loops around its faces, all but one, as a basis; the whole surface is
    their Murasugi sum along the discs.
    """
    diagram = OrientedDiagram.from_pd(pd)
    size = len(diagram.faces)
    full = [[0] * size for _ in range(size)]
    region = list(range(size))

    def find(face):
        while region[face] != face:
            face = region[face]
        return face

    halves = [0] * size
    ahead, behind = [], []
    for crossing, sign in zip(diagram.crossings, diagram.signs):
        # Both strands pointing up, the band joins a left strand to a right one, between the face
        # ahead and the face behind.
        left_out, right_in = (2, 0) if sign > 0 else (3, 1)
        ahead.append(diagram.face_on[crossing[left_out], False])
        behind.append(diagram.face_on[crossing[right_in], True])
        halves[ahead[-1]] -= sign
        halves[behind[-1]] -= sign
        full[ahead[-1]][behind[-1]] += (sign + 1) // 2
        full[behind[-1]][ahead[-1]] += (sign - 1) // 2
        region[find(ahead[-1])] = find(behind[-1])
    for face, count in enumerate(halves):
        full[face][face] += count // 2

    for name in set(diagram.circle.values()):
        # Along the circle, the bands on its left and on its right, and the face beside each gap.
        arc, place = name, 0
        bands: dict = {True: [], False: []}
        while True:
            index, position = diagram.head[arc]
            # The strand on the right, going up, has the band on its left.
            on_right = (position == 0) == (diagram.signs[index] > 0)
            bands[on_right].append((place, arc))
            arc, place = diagram.after_smoothing(arc), place + 1
            if arc == name:
                break
        chords = {}
        for on_left, met in bands.items():
            chords[on_left] = []
            for (start, _), (stop, before) in zip(met, met[1:] + met[:1]):
                face = diagram.face_on[before, on_left]
                # A loop keeps its face on the left, so it runs back along a circle on its right.
                chords[on_left].append((face, start, stop) if on_left else (face, stop, start))

        def within(point, start, stop):
            return 0 < (point - start) % place < (stop - start) % place

        for one, p, q in chords[True]:
            for other, r, s in chords[False]:
                full[one][other] -= within(r, p, q) - within(s, p, q)

    kept = [face for face in range(size) if find(face) != face]
    return [[full[a][b] for b in kept] for a in kept]


def nonsingular(seifert: Matrix) -> Matrix:
    """An S-equivalent matrix of nonzero determinant, or the empty one."""
    v = seifert
    while v and (null := kernel(v)):
        # V x = 0 on the null space, so x V pairs it perfectly with vectors y. Split both off: V on
        # what is orthogonal to them under V - V^T is S-equivalent to V.
        form, transform = hermite(transpose(product(null, v)))
        rank = len(null)
        if form[:rank] != identity(rank):
            raise ArithmeticError("V - V^T is not unimodular: not a Seifert matrix of a knot.")
        dual, rest = transform[:rank], transform[rank:]
        skew = [[x - y for x, y in zip(row, column)] for row, column in zip(v, transpose(v))]
        pairing = product(product(rest, transpose(skew)), transpose(dual))
        orthogonal = [[x + y for x, y in zip(vector, shift)]
                      for vector, shift in zip(rest, product(pairing, null))]
        basis = [row for row in hermite(orthogonal)[0] if any(row)]
        v = product(product(basis, v), transpose(basis))
    return v


def _symmetrized(v: Matrix) -> Matrix:
    return [[x + y for x, y in zip(row, column)] for row, column in zip(v, transpose(v))]


def determinant(seifert: Matrix) -> int:
    """|det(V + V^T)|."""
    return abs(integer_matrices.determinant(_symmetrized(seifert)))


def signature(seifert: Matrix) -> int:
    """The signature of V + V^T."""
    return integer_matrices.signature(_symmetrized(seifert))


def _lagrange_coeffs(xs: list[int], ys: list[int]) -> list[Fraction]:
    """Monomial coefficients (ascending, exact) of the polynomial through (xs, ys)."""
    n = len(xs)
    out = [Fraction(0)] * n
    for k in range(n):
        basis = [Fraction(1)]
        denom = Fraction(1)
        for m in range(n):
            if m == k:
                continue
            shifted = [Fraction(0)] * (len(basis) + 1)
            for i, c in enumerate(basis):
                shifted[i] += -xs[m] * c
                shifted[i + 1] += c
            basis = shifted
            denom *= xs[k] - xs[m]
        for i, c in enumerate(basis):
            out[i] += ys[k] * c / denom
    return out


def nakanishi_lower_bound(seifert: Matrix) -> int:
    """A lower bound on the Nakanishi index: the generators of the Alexander module over Q[t, 1/t].

    The number of invariant factors of ``t V - V^T`` over Q[t] that are not units of Q[t, 1/t].
    It is at most the Nakanishi index (which counts generators over Z[t, 1/t]), and equal to it
    when the rational module already needs that many.
    """
    from fractions import Fraction

    from ..algebra.polynomial_smith import laurent_nonunit_count

    v = nonsingular(seifert)
    if not v:
        return 0
    size = len(v)
    presentation = [[[Fraction(-v[j][i]), Fraction(v[i][j])] for j in range(size)]
                    for i in range(size)]
    return laurent_nonunit_count(presentation)


def canonical_alexander(coeffs) -> tuple[int, ...]:
    """Canonical representative of a Laurent Alexander polynomial."""
    c = [int(v) for v in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    lo = 0
    while lo < len(c) and c[lo] == 0:
        lo += 1
    c = c[lo:] or [0]
    if c[0] < 0:
        c = [-v for v in c]
    return tuple(c)


def alexander_in_u(alexander) -> list:
    """The coefficients of p, constant first, with t^-g Delta(t) = p(t + 1/t)."""
    genus = (len(alexander) - 1) // 2
    power = [[2], [0, 1]]  # t^k + t^-k as polynomials in u = t + 1/t
    while len(power) <= genus:
        shifted = [0] + power[-1]
        power.append([a - b for a, b in zip(shifted, power[-2] + [0] * len(shifted))])
    total = [alexander[genus]] + [0] * genus
    for k in range(1, genus + 1):
        for degree, coefficient in enumerate(power[k]):
            total[degree] += alexander[genus + k] * coefficient
    return total


def conway_polynomial(seifert: Matrix) -> tuple[int, ...]:
    """Coefficients of 1, z^2, z^4, ..."""
    return conway_from_alexander(alexander_polynomial(seifert))


def conway_from_alexander(alexander) -> tuple[int, ...]:
    p = [sum(alexander) * c for c in alexander_in_u(alexander)]  # Delta(1) = 1
    # u = z^2 + 2
    shifted: list[int] = []
    for coefficient in reversed(p):
        shifted = [2 * a + b for a, b in zip(shifted + [0], [0] + shifted)]
        shifted[0] += coefficient
    return tuple(shifted)


def arf_invariant(seifert: Matrix) -> int:
    conway = conway_polynomial(seifert)
    arf = conway[1] % 2 if len(conway) > 1 else 0
    if (determinant(seifert) % 8 in (1, 7)) != (arf == 0):
        raise ArithmeticError("the Arf invariant and the determinant mod 8 disagree.")
    return arf


def alexander_polynomial(seifert: Matrix) -> tuple[int, ...]:
    """det(V - t V^T) up to a unit, by exact interpolation."""
    v = seifert
    n = len(v)
    if n == 0:
        return (1,)
    xs = list(range(n + 1))
    ys = [
        integer_matrices.determinant([[v[i][j] - x * v[j][i] for j in range(n)] for i in range(n)])
        for x in xs
    ]
    coeffs = []
    for c in _lagrange_coeffs(xs, ys):
        if c.denominator != 1:
            raise ArithmeticError(f"non-integer Alexander coefficient {c}")
        coeffs.append(int(c))
    return canonical_alexander(coeffs)
