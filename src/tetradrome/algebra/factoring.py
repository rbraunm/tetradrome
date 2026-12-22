# SPDX-License-Identifier: Apache-2.0

"""Factoring integer polynomials (Zassenhaus): factor mod a prime, lift, recombine.

A polynomial is a list of integer coefficients, constant first, with no trailing zero.
"""
from __future__ import annotations

import random
from itertools import combinations
from math import comb, gcd, isqrt

from . import real_roots


def _trimmed(p) -> list:
    p = list(p)
    while p and not p[-1]:
        p.pop()
    return p


def times(p, q) -> list:
    if not p or not q:
        return []
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] += a * b
    return out


def _mod(p, m) -> list:
    return _trimmed([c % m for c in p])


def _plus(p, q, m, sign=1) -> list:
    size = max(len(p), len(q))
    return _mod([(p[i] if i < len(p) else 0) + sign * (q[i] if i < len(q) else 0)
                 for i in range(size)], m)


def _divided(p, q, m) -> tuple[list, list]:
    """Quotient and remainder modulo m; q's leading coefficient is a unit there."""
    remainder, inverse = _mod(p, m), pow(q[-1], -1, m)
    quotient = [0] * max(len(remainder) - len(q) + 1, 0)
    while len(remainder) >= len(q):
        shift, factor = len(remainder) - len(q), remainder[-1] * inverse % m
        quotient[shift] = factor
        remainder = _mod([c - factor * q[i - shift] if i >= shift else c
                          for i, c in enumerate(remainder)], m)
    return _trimmed(quotient), remainder


def _gcd(p, q, prime) -> list:
    while q:
        p, q = q, _divided(p, q, prime)[1]
    inverse = pow(p[-1], -1, prime)
    return [c * inverse % prime for c in p]


def _bezout(p, q, prime) -> tuple[list, list]:
    """``(s, t)`` with s p + t q = 1 for coprime p and q."""
    r0, r1, s0, s1, t0, t1 = p, q, [1], [], [], [1]
    while r1:
        quotient, r2 = _divided(r0, r1, prime)
        r0, r1 = r1, r2
        s0, s1 = s1, _plus(s0, _mod(times(quotient, s1), prime), prime, -1)
        t0, t1 = t1, _plus(t0, _mod(times(quotient, t1), prime), prime, -1)
    inverse = pow(r0[0], -1, prime)
    return [c * inverse % prime for c in s0], [c * inverse % prime for c in t0]


def _power(base, exponent, modulus, prime) -> list:
    result = [1]
    while exponent:
        if exponent & 1:
            result = _divided(times(result, base), modulus, prime)[1]
        base = _divided(times(base, base), modulus, prime)[1]
        exponent >>= 1
    return result


def _factors_mod(p, prime) -> list:
    """The monic irreducible factors of a monic squarefree p modulo an odd prime."""
    found, rest, power, degree = [], p, [0, 1], 0
    while len(rest) > 1:
        degree += 1
        if 2 * degree > len(rest) - 1:
            found.append((len(rest) - 1, rest))
            break
        power = _power(power, prime, rest, prime)
        together = _gcd(rest, _plus(power, [0, 1], prime, -1), prime)
        if len(together) > 1:
            found.append((degree, together))
            rest = _divided(rest, together, prime)[0]
            power = _divided(power, rest, prime)[1]
    # Split each product of factors of equal degree (Cantor and Zassenhaus).
    source, split = random.Random(0), []
    while found:
        degree, product = found.pop()
        if len(product) - 1 == degree:
            split.append(product)
            continue
        trial = _trimmed([source.randrange(prime) for _ in range(len(product) - 1)])
        if len(trial) < 2:
            found.append((degree, product))
            continue
        half = _power(trial, (prime ** degree - 1) // 2, product, prime)
        part = _gcd(product, _plus(half, [1], prime, -1), prime)
        if 1 < len(part) < len(product):
            found += [(degree, part), (degree, _divided(product, part, prime)[0])]
        else:
            found.append((degree, product))
    return split


def _lifted(p, factors, prime, bound) -> tuple[list, int]:
    """Monic factors of p / lc(p) modulo a power of the prime beyond ``bound`` (Hensel)."""
    modulus = prime
    while modulus <= bound:
        modulus *= prime
    if len(factors) == 1:
        inverse = pow(p[-1], -1, modulus)
        return [_mod([c * inverse for c in p], modulus)], modulus
    half = len(factors) // 2
    g, h = [p[-1] % prime], [1]
    for factor in factors[:half]:
        g = _mod(times(g, factor), prime)
    for factor in factors[half:]:
        h = _mod(times(h, factor), prime)
    s, t = _bezout(g, h, prime)
    m = prime
    while m < modulus:
        m = min(m * m, modulus)
        error = _plus(p, times(g, h), m, -1)
        quotient, remainder = _divided(times(s, error), h, m)
        g = _plus(g, _plus(times(t, error), times(quotient, g), m), m)
        h = _plus(h, remainder, m)
        excess = _plus(_plus(times(s, g), times(t, h), m), [1], m, -1)
        quotient, remainder = _divided(times(s, excess), h, m)
        s = _plus(s, remainder, m, -1)
        t = _plus(t, _plus(times(t, excess), times(quotient, g), m), m, -1)
    left, _ = _lifted(g, factors[:half], prime, bound)
    right, _ = _lifted(h, factors[half:], prime, bound)
    return left + right, modulus


def _primitive(p) -> list:
    content = gcd(*p)
    return [c // content for c in p] if p[-1] > 0 else [-c // content for c in p]


def _exact_quotient(p, q):
    """p / q over the integers, or None."""
    remainder, quotient = list(p), [0] * (len(p) - len(q) + 1)
    for shift in range(len(p) - len(q), -1, -1):
        factor, rest = divmod(remainder[shift + len(q) - 1], q[-1])
        if rest:
            return None
        quotient[shift] = factor
        for i, c in enumerate(q):
            remainder[shift + i] -= factor * c
    return None if any(remainder) else quotient


def _primes():
    n = 3
    while True:
        if all(n % d for d in range(3, isqrt(n) + 1, 2)):
            yield n
        n += 2


def _irreducible_factors(p) -> list:
    """The irreducible factors of a primitive squarefree p of positive degree."""
    degree = len(p) - 1
    if degree == 1:
        return [p]
    choices = []
    for prime in _primes():
        if p[-1] % prime == 0:
            continue
        monic = _mod([c * pow(p[-1], -1, prime) for c in p], prime)
        slope = _mod([i * c for i, c in enumerate(monic)][1:], prime)
        if not slope or len(_gcd(monic, slope, prime)) > 1:
            continue
        choices.append((_factors_mod(monic, prime), prime))
        if len(choices) == 3 or len(choices[-1][0]) == 1:
            break
    modular, prime = min(choices, key=lambda choice: len(choice[0]))
    if len(modular) == 1:
        return [p]
    # Mignotte's bound on a factor's coefficients, times the leading one, and room for signs.
    largest = comb(degree, degree // 2) * (isqrt(sum(c * c for c in p)) + 1)
    lifted, modulus = _lifted(p, modular, prime, 2 * largest * abs(p[-1]))
    found, rest, size = [], p, 1
    while 2 * size <= len(lifted):
        for chosen in combinations(range(len(lifted)), size):
            product = [rest[-1]]
            for index in chosen:
                product = _mod(times(product, lifted[index]), modulus)
            candidate = _primitive(_trimmed([c - modulus if 2 * c > modulus else c
                                             for c in product]))
            quotient = _exact_quotient(rest, candidate)
            if quotient is not None:
                found.append(candidate)
                rest = _primitive(quotient)
                lifted = [f for index, f in enumerate(lifted) if index not in chosen]
                break
        else:
            size += 1
    return found + ([rest] if len(rest) > 1 else [])


def factored(p) -> list[tuple[list, int]]:
    """``(irreducible primitive factor, multiplicity)``, without the constant."""
    p = _trimmed(p)
    if not p:
        raise ValueError("the zero polynomial has no factorization.")
    result = []
    for multiplicity, part in real_roots.squarefree_parts(p):
        scale = 1
        for c in part:
            scale = scale * c.denominator // gcd(scale, c.denominator)
        for factor in _irreducible_factors(_primitive([int(c * scale) for c in part])):
            result.append((factor, multiplicity))
    return sorted(result, key=lambda pair: (len(pair[0]), pair))
