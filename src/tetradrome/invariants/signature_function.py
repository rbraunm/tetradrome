# SPDX-License-Identifier: Apache-2.0

"""The Levine-Tristram signature function, exactly.

sigma(w) is the signature of (1 - w) V + (1 - conj w) V^T for w = e^(i theta) on the unit circle. It
is constant between roots of the Alexander polynomial, so it is read at one rational point of each
arc and at each root. Everything is written in u = w + 1/w = 2 cos theta.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from math import lcm

from ..algebra import integer_matrices, real_roots
from ..algebra.integer_matrices import Matrix
from ..algebra.real_roots import RealRoot
from .seifert import alexander_in_u, alexander_polynomial

_DIGITS = 10


@dataclass(frozen=True)
class SignatureBreak:
    """A root of the Alexander polynomial on the circle, and the function around it."""

    angle: Decimal  # theta / pi, to ten places
    before: int
    at: int
    after: int
    nullity: int  # of the form at the root
    # The root exactly: the one zero in the interval of an integer polynomial in u, constant first.
    polynomial: tuple | None = field(default=None, compare=False)
    interval: tuple | None = field(default=None, compare=False)


def _hermitian(v: Matrix, tangent: Fraction):
    """Real and imaginary parts of the form at the w with tan(theta / 2) = ``tangent``."""
    scale = 1 + tangent * tangent
    cosine, sine = (1 - tangent * tangent) / scale, 2 * tangent / scale
    size = range(len(v))
    real = [[(1 - cosine) * (v[i][j] + v[j][i]) for j in size] for i in size]
    imaginary = [[sine * (v[j][i] - v[i][j]) for j in size] for i in size]
    return real, imaginary


def _signature_at(v: Matrix, tangent: Fraction) -> int:
    real, imaginary = _hermitian(v, tangent)
    doubled = [row + [-x for x in other] for row, other in zip(real, imaginary)]
    doubled += [list(other) + list(row) for row, other in zip(real, imaginary)]
    return integer_matrices.signature(doubled) // 2


def _characteristic(v: Matrix, tangent: Fraction) -> list:
    """The characteristic polynomial's coefficients at w, leading first (Faddeev-LeVerrier)."""
    real, imaginary = _hermitian(v, tangent)
    size = len(v)
    span = range(size)

    def multiply(a, b):
        return [[(sum(a[i][k][0] * b[k][j][0] - a[i][k][1] * b[k][j][1] for k in span),
                  sum(a[i][k][0] * b[k][j][1] + a[i][k][1] * b[k][j][0] for k in span))
                 for j in span] for i in span]

    form = [[(real[i][j], imaginary[i][j]) for j in span] for i in span]
    coefficients, power = [Fraction(1)], form
    for k in range(1, size + 1):
        coefficient = -sum(power[i][i][0] for i in span) / k
        coefficients.append(coefficient)
        shifted = [[(x + coefficient if i == j else x, y) for j, (x, y) in enumerate(row)]
                   for i, row in enumerate(power)]
        power = multiply(form, shifted)
    return coefficients


def _interpolated(points: list, values: list) -> list:
    """The polynomial through the points, by Newton's divided differences."""
    differences = list(values)
    for order in range(1, len(points)):
        for k in range(len(points) - 1, order - 1, -1):
            differences[k] = ((differences[k] - differences[k - 1])
                              / (points[k] - points[k - order]))
    result = [Fraction(0)]
    for point, difference in zip(reversed(points), reversed(differences)):
        result = [a - point * b for a, b in zip([Fraction(0)] + result, result + [Fraction(0)])]
        result[0] += difference
    return real_roots.trimmed(result)


def _at_root(v: Matrix, root: RealRoot) -> tuple[int, int]:
    """Signature and nullity: the form's eigenvalues are real, so Descartes's rule is exact."""
    size = len(v)
    tangents = [Fraction(k + 1, size + 2) for k in range(size + 1)]
    points = [2 * (1 - t * t) / (1 + t * t) for t in tangents]
    columns = list(zip(*(_characteristic(v, t) for t in tangents)))
    signs = [root.sign_of(_interpolated(points, list(column))) for column in columns]
    alternated = [sign * (-1) ** k for k, sign in enumerate(signs)]

    def changes(sequence):
        kept = [sign for sign in sequence if sign]
        return sum(a != b for a, b in zip(kept, kept[1:]))

    nullity = next(k for k, sign in enumerate(reversed(signs)) if sign)
    return changes(signs) - changes(alternated), nullity


def _rational_tangent(low: Fraction, high: Fraction) -> Fraction:
    """A rational tan(theta / 2) whose u = 2 cos theta lies in (low, high)."""
    # u = 2 (1 - s^2) / (1 + s^2) falls as s grows, so bisect on s.
    below, above = Fraction(0), Fraction(1)
    while 2 * (1 - above * above) / (1 + above * above) >= high:
        above *= 2
    while True:
        middle = (below + above) / 2
        u = 2 * (1 - middle * middle) / (1 + middle * middle)
        if low < u < high:
            return middle
        if u >= high:
            below = middle
        else:
            above = middle


def _angle(root: RealRoot) -> Decimal:
    """theta / pi at the root, rounded correctly to ten places."""
    root.within(Fraction(1, 10 ** 30))
    with localcontext() as context:
        context.prec = 50
        half = Decimal(root.low.numerator) / root.low.denominator / 2
        tangent = ((1 - half) / (1 + half)).sqrt()
        angle = 2 * _arctangent(tangent) / (4 * _arctangent(Decimal(1)))
        return angle.quantize(Decimal(1).scaleb(-_DIGITS))


def _arctangent(x: Decimal) -> Decimal:
    halvings = 0
    while abs(x) > Decimal("0.01"):
        x = x / (1 + (1 + x * x).sqrt())
        halvings += 1
    term, total, k = x, x, 1
    while abs(term) > Decimal(10) ** -48:
        term = -term * x * x
        k += 2
        total += term / k
    return total * 2 ** halvings


def signature_function(seifert: Matrix) -> tuple[SignatureBreak, ...]:
    """The breaks for 0 < theta < pi, theta increasing; the function is 0 before the first."""
    if not seifert:
        return ()
    roots = []
    for multiplicity, part in real_roots.squarefree_parts(
            alexander_in_u(alexander_polynomial(seifert))):
        roots += [(root, multiplicity) for root in real_roots.roots_between(part, -2, 2)]
    if not roots:
        return ()
    # Refine until the isolating intervals are disjoint and leave room at both ends.
    roots.sort(key=lambda pair: -pair[0].low)
    while (roots[0][0].high >= 2 or roots[-1][0].low <= -2
           or any(right.high >= left.low for (left, _), (right, _) in zip(roots, roots[1:]))):
        for root, _ in roots:
            root.refine()
        roots.sort(key=lambda pair: -pair[0].low)

    edges = [Fraction(2)] + [x for root, _ in roots for x in (root.high, root.low)] + [Fraction(-2)]
    between = [_signature_at(seifert, _rational_tangent(edges[k + 1], edges[k]))
               for k in range(0, len(edges), 2)]
    breaks = []
    for (root, multiplicity), before, after in zip(roots, between, between[1:]):
        # At a simple root one eigenvalue crosses zero.
        at, nullity = (((before + after) // 2, 1) if multiplicity == 1
                       else _at_root(seifert, root))
        denominator = lcm(*(c.denominator for c in root.polynomial))
        breaks.append(SignatureBreak(
            _angle(root), before, at, after, nullity,
            tuple(int(c * denominator) for c in root.polynomial), (root.low, root.high)))
    return tuple(breaks)

