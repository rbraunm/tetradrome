# SPDX-License-Identifier: Apache-2.0

"""Dotted cobordisms between crossingless matchings (Bar-Natan, arXiv:math/0410495).

A matching pairs the points where a horizontal line cuts the diagram: ``points(a)[p]`` is p's
partner. Matchings are known by number, which makes the tables here quick to look up. Modulo the
local relations every cobordism from a to b is a combination of discs, one for each circle of a
glued to b, each with at most one dot. So a morphism is ``{mask: coefficient}``, the mask's bits the
dotted circles in order of their least points.

The theory is x^2 = h x: a dot is x, a handle is 2x - h, and h = 0 is Khovanov's. A power of h is not
stored, since the gradings of the two ends determine it.
"""
from __future__ import annotations

from functools import lru_cache

Matching = int

_points: list = []
_number: dict = {}


def number(partners: tuple) -> Matching:
    if partners not in _number:
        _number[partners] = len(_points)
        _points.append(partners)
    return _number[partners]


def points(a: Matching) -> tuple:
    return _points[a]


@lru_cache(maxsize=None)
def circles(a: Matching, b: Matching) -> tuple:
    """For each point, the number of the circle of a glued to b through it."""
    lower, upper = points(a), points(b)
    name: list = [None] * len(lower)
    count = 0
    for start in range(len(lower)):
        if name[start] is None:
            point = start
            while name[point] is None:
                name[point] = count
                point = lower[point]
                name[point] = count
                point = upper[point]
            count += 1
    return tuple(name)


@lru_cache(maxsize=None)
def _spread(boundaries: int, dots: int, genus: int, deformed: bool) -> tuple:
    """A connected surface as discs: ``(dotted boundaries as a mask, coefficient)`` terms."""
    # x^dots (2x - h)^genus = one + dotted x, up to powers of h
    one, dotted = (1, 0) if not dots else (0, 1 if deformed or dots == 1 else 0)
    for _ in range(genus):
        if deformed:
            one, dotted = -one, 2 * one + dotted
        else:
            one, dotted = 0, 2 * one
    full = (1 << boundaries) - 1
    terms = {full: dotted} if dotted else {}
    if one:
        for mask in range(full):
            missing = boundaries - mask.bit_count()
            if deformed or missing == 1:
                terms[mask] = terms.get(mask, 0) + (one if missing % 2 else -one)
    return tuple((mask, c) for mask, c in terms.items() if c)


def _glued(parts: list, dots_of) -> list:
    """The product of ``_spread`` over surfaces ``(boundary bits, dot sources, genus)``."""
    terms = [(0, 1)]
    for bits, sources, genus, deformed in parts:
        spread = _spread(len(bits), dots_of(sources), genus, deformed)
        terms = [(mask | sum(bit for k, bit in enumerate(bits) if chosen >> k & 1), c * factor)
                 for mask, c in terms for chosen, factor in spread]
    return terms


@lru_cache(maxsize=None)
def _composition(a: Matching, b: Matching, c: Matching, deformed: bool) -> tuple:
    """The surfaces of a -> b -> c: ``(result bits, (first mask, second mask), genus, deformed)``."""
    first, second, whole = circles(a, b), circles(b, c), circles(a, c)
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for p in range(len(first)):
        parent[find(("f", first[p]))] = find(("s", second[p]))
    surfaces: dict = {}
    for p in range(len(first)):
        members = surfaces.setdefault(find(("f", first[p])), (set(), set(), set(), set()))
        members[0].add(first[p])
        members[1].add(second[p])
        members[2].add(whole[p])
        members[3].add(p)
    parts = []
    for one, two, result, along in surfaces.values():
        euler = len(one) + len(two) - len(along) // 2
        parts.append((tuple(1 << r for r in sorted(result)),
                      (sum(1 << f for f in one), sum(1 << s for s in two)),
                      (2 - euler - len(result)) // 2, deformed))
    return tuple(parts)


class _Compositions(dict):
    """``self[first, second]``: the terms of ``first: a -> b`` followed by ``second: b -> c``."""

    def __init__(self, a: Matching, b: Matching, c: Matching, deformed: bool):
        super().__init__()
        self._parts = _composition(a, b, c, deformed)

    def __missing__(self, masks):
        first, second = masks
        self[masks] = terms = tuple(_glued(
            self._parts, lambda source: ((first & source[0]).bit_count()
                                         + (second & source[1]).bit_count())))
        return terms


@lru_cache(maxsize=None)
def compositions(a: Matching, b: Matching, c: Matching, deformed: bool) -> _Compositions:
    return _Compositions(a, b, c, deformed)


@lru_cache(maxsize=None)
def cupped(a: Matching, at: int) -> Matching:
    """``a`` with a new arc between new points ``at`` and ``at + 1``."""
    moved = [p + 2 * (p >= at) for p in points(a)]
    return number(tuple(moved[:at] + [at + 1, at] + moved[at:]))


@lru_cache(maxsize=None)
def capped(a: Matching, at: int) -> Matching:
    """``a`` with points ``at`` and ``at + 1`` joined; a closed circle is left out."""
    joined = list(points(a))
    left, right = joined[at], joined[at + 1]
    if left != at + 1:
        joined[left], joined[right] = right, left
    del joined[at:at + 2]
    return number(tuple(p - 2 * (p > at) for p in joined))


@lru_cache(maxsize=None)
def variants(a: Matching, at: int) -> tuple:
    """The q-shifts of the summands of ``a`` capped: two when that closes a circle."""
    return (1, -1) if points(a)[at] == at + 1 else (0,)


@lru_cache(maxsize=None)
def capped_morphism(a: Matching, b: Matching, at: int, mask: int, deformed: bool) -> tuple:
    """A disc combination a -> b capped: ``(source summand, target summand, mask, coefficient)``."""
    before = circles(a, b)
    below, above = capped(a, at), capped(b, at)
    after = circles(below, above)
    kept = [p for p in range(len(before)) if p not in (at, at + 1)]
    lands = {}
    for new, old in enumerate(kept):
        lands.setdefault(before[old], set()).add(after[new])
    source_closes, target_closes = points(a)[at] == at + 1, points(b)[at] == at + 1

    fixed = 0
    joined = {before[at], before[at + 1]}
    for circle, image in lands.items():
        if circle not in joined and mask >> circle & 1:
            fixed |= 1 << next(iter(image))
    dots = sum(mask >> circle & 1 for circle in joined)
    result = sorted(set().union(*(lands.get(circle, set()) for circle in joined)))
    # Boundary circles of the one new surface, closed ones first.
    bits = [("source",)] * source_closes + [("target",)] * target_closes + result
    terms = []
    for chosen, factor in _spread(len(bits), dots, 0, deformed):
        new, source_dot, target_dot = fixed, 0, 0
        for k, bit in enumerate(bits):
            if chosen >> k & 1:
                if bit == ("source",):
                    source_dot = 1
                elif bit == ("target",):
                    target_dot = 1
                else:
                    new |= 1 << bit
        # Delooping: a closed circle is the empty set shifted by +1 and by -1.
        sources = ([(0, 1)] if source_dot else []) + (
            [(1, 1)] if not source_dot or deformed else []) if source_closes else [(0, 1)]
        targets = [(target_dot, 1)] if target_closes else [(0, 1)]
        terms += [(s, t, new, factor * x * y) for s, x in sources for t, y in targets]
    return tuple(terms)


@lru_cache(maxsize=None)
def cupped_mask(a: Matching, b: Matching, at: int, mask: int) -> int:
    """The mask of a morphism a -> b beside an identity on a new arc at ``at``."""
    old, new = circles(a, b), circles(cupped(a, at), cupped(b, at))
    result = 0
    for p in range(len(old)):
        if mask >> old[p] & 1:
            result |= 1 << new[p + 2 * (p >= at)]
    return result


@lru_cache(maxsize=None)
def turned(a: Matching, at: int) -> Matching:
    """``a`` with the strands at ``at`` and ``at + 1`` capped off and a new arc put there."""
    return cupped(capped(a, at), at)


@lru_cache(maxsize=None)
def turned_morphism(a: Matching, b: Matching, at: int, mask: int, deformed: bool) -> tuple:
    below, above = capped(a, at), capped(b, at)
    return tuple((s, t, cupped_mask(below, above, at, new), c)
                 for s, t, new, c in capped_morphism(a, b, at, mask, deformed))


@lru_cache(maxsize=None)
def saddle(a: Matching, at: int, deformed: bool) -> tuple:
    """The saddle from ``a`` to ``a`` turned: ``(target summand, mask, coefficient)`` terms."""
    if points(a)[at] != at + 1:
        return ((0, 0, 1),)
    dot = 1 << circles(a, a)[at]
    return ((0, dot, 1), (0, 0, -1), (1, 0, 1)) if deformed else ((0, dot, 1), (1, 0, 1))


@lru_cache(maxsize=None)
def saddle_back(a: Matching, at: int) -> tuple:
    """The saddle from ``a`` turned to ``a``: ``(source summand, mask, coefficient)`` terms."""
    if points(a)[at] != at + 1:
        return ((0, 0, 1),)
    return ((0, 0, 1), (1, 1 << circles(a, a)[at], 1))
