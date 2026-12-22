# SPDX-License-Identifier: Apache-2.0

"""Real roots of rational polynomials, isolated and compared exactly.

A polynomial is a list of coefficients, the constant term first, with no trailing zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

Polynomial = list


def trimmed(p) -> Polynomial:
    p = [Fraction(c) for c in p]
    while p and not p[-1]:
        p.pop()
    return p


def value(p: Polynomial, x) -> Fraction:
    total = Fraction(0)
    for coefficient in reversed(p):
        total = total * x + coefficient
    return total


def derivative(p: Polynomial) -> Polynomial:
    return [k * c for k, c in enumerate(p)][1:]


def divided(p: Polynomial, q: Polynomial) -> tuple[Polynomial, Polynomial]:
    """Quotient and remainder."""
    remainder = list(p)
    quotient = [Fraction(0)] * max(len(p) - len(q) + 1, 0)
    for shift in range(len(p) - len(q), -1, -1):
        factor = remainder[shift + len(q) - 1] / q[-1]
        quotient[shift] = factor
        for k, c in enumerate(q):
            remainder[shift + k] -= factor * c
    return trimmed(quotient), trimmed(remainder[:len(q) - 1])


def common_divisor(p: Polynomial, q: Polynomial) -> Polynomial:
    """The monic greatest common divisor."""
    while q:
        p, q = q, divided(p, q)[1]
    return [c / p[-1] for c in p]


def squarefree_parts(p: Polynomial) -> list[tuple[int, Polynomial]]:
    """``(k, q)``: the roots of q are the roots of p of multiplicity k (Yun's algorithm)."""
    p = trimmed(p)
    slope = derivative(p)
    shared = common_divisor(p, slope) if slope else [Fraction(1)]
    b, c = divided(p, shared)[0], divided(slope, shared)[0] if slope else []
    parts, k = [], 1
    while len(b) > 1:
        d = trimmed([x - y for x, y in zip(c + [0] * len(b), derivative(b) + [0] * len(b))])
        part = common_divisor(b, d) if d else [x / b[-1] for x in b]
        if len(part) > 1:
            parts.append((k, part))
        b, c = divided(b, part)[0], divided(d, part)[0] if d else []
        k += 1
    return parts


def _changes(chain, x) -> int:
    signs = [v > 0 for v in (value(p, x) for p in chain) if v]
    return sum(a != b for a, b in zip(signs, signs[1:]))


@dataclass
class RealRoot:
    """The one root of a squarefree polynomial in the open interval (low, high)."""

    polynomial: Polynomial
    low: Fraction
    high: Fraction

    def refine(self) -> None:
        middle = (self.low + self.high) / 2
        at = value(self.polynomial, middle)
        if not at:
            width = (self.high - self.low) / 4
            self.low, self.high = middle - width, middle + width
        elif (at > 0) == (value(self.polynomial, self.low) > 0):
            self.low = middle
        else:
            self.high = middle

    def within(self, width) -> None:
        while self.high - self.low > width:
            self.refine()

    def sign_of(self, q: Polynomial) -> int:
        """The sign of q at this root."""
        q = trimmed(q)
        if not q:
            return 0
        shared = common_divisor(self.polynomial, q)
        if len(shared) > 1 and (value(shared, self.low) > 0) != (value(shared, self.high) > 0):
            return 0
        chain = _sturm(q)
        while (_changes(chain, self.low) != _changes(chain, self.high)
               or not value(q, self.low) or not value(q, self.high)):
            self.refine()
        return 1 if value(q, self.low) > 0 else -1


def _sturm(p: Polynomial) -> list:
    chain = [p, derivative(p)]
    while chain[-1]:
        chain.append([-c for c in divided(chain[-2], chain[-1])[1]])
    return chain[:-1]


def roots_between(p: Polynomial, low, high) -> list[RealRoot]:
    """The roots of a squarefree p in (low, high), increasing; p is nonzero at both ends."""
    p = trimmed(p)
    if len(p) < 2:
        return []
    chain = _sturm(p)
    found = []
    waiting = [(Fraction(low), Fraction(high))]
    while waiting:
        a, b = waiting.pop()
        count = _changes(chain, a) - _changes(chain, b)
        if count == 1:
            found.append(RealRoot(p, a, b))
        elif count > 1:
            middle = (a + b) / 2
            while not value(p, middle):
                middle = (a + middle) / 2
            waiting += [(a, middle), (middle, b)]
    return sorted(found, key=lambda root: root.low)
