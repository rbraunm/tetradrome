# SPDX-License-Identifier: Apache-2.0

"""Skein polynomials of a knot, scanning a Morse presentation.

What lies below a horizontal line is a combination of stacks: arcs joining the line's points in
pairs, each arc embedded, each wholly above the next, two arcs crossing at most once. A stack in
order of least endpoints is determined by its pairing, and the skein relation puts any stack in
that order, so a line of 2k points needs (2k - 1)!! pairings for Kauffman's polynomial, the k! that
respect the orientation for HOMFLY, and the Catalan number without crossings for the bracket.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..errors import TetradromeError

# A small Laurent polynomial in the framing variable a and in z: {(a, z): coefficient}.
_ONE = {(0, 0): 1}


@dataclass(frozen=True)
class Skein:
    """X = switched * (X with the crossing switched) + z (clockwise * S + counterclockwise * S').

    S joins each end of the overstrand to the next end clockwise, S' to the next counterclockwise.
    ``bracket`` resolves every crossing instead, into a S + S' / a.
    """

    name: str
    switched: int
    clockwise: int
    counterclockwise: int
    loop: tuple
    oriented: bool = False
    bracket: bool = False


KAUFFMAN = Skein("kauffman", -1, 1, 1, (((1, -1), 1), ((-1, -1), 1), ((0, 0), -1)))
HOMFLY = Skein("homfly", 1, 1, -1, (((1, -1), 1), ((-1, -1), -1)), oriented=True)
BRACKET = Skein("bracket", 0, 1, 1, (((2, 0), -1), ((-2, 0), -1)), bracket=True)


def _add_to(total: dict, terms: dict, factor: dict) -> None:
    for state, polynomial in terms.items():
        sums = total.setdefault(state, {})
        for (a, z), c in polynomial.items():
            for (da, dz), d in factor.items():
                power = (a + da, z + dz)
                sums[power] = sums.get(power, 0) + c * d


def _cleaned(total: dict) -> dict:
    trimmed = {state: {power: c for power, c in polynomial.items() if c}
               for state, polynomial in total.items()}
    return {state: polynomial for state, polynomial in trimmed.items() if polynomial}


def _arc(p: int, q: int) -> tuple:
    return (p, q) if p < q else (q, p)


def _cross(one: tuple, other: tuple) -> bool:
    return (one[0] < other[0] < one[1]) != (one[0] < other[1] < one[1])


def _smoothings(skein: Skein, over: tuple, under: tuple, upward) -> list:
    """The pairs of arcs, with their signs, that the skein relation puts for one crossing."""
    (p, q), (r, s) = over, under
    if p < r:
        clockwise, counterclockwise = (_arc(p, r), _arc(q, s)), (_arc(p, s), _arc(q, r))
    else:
        clockwise, counterclockwise = (_arc(p, s), _arc(q, r)), (_arc(p, r), _arc(q, s))
    return [(arcs, sign) for arcs, sign in ((clockwise, skein.clockwise),
                                            (counterclockwise, skein.counterclockwise))
            if not skein.oriented or all(upward[x] != upward[y] for x, y in arcs)]


def _exchanged(skein: Skein, stack: tuple, at: int, upward) -> list:
    """The stack whose layers ``at`` and ``at + 1`` change places: ``(stack, factor)`` terms."""
    over, under = stack[at], stack[at + 1]
    before, after = stack[:at], stack[at + 2:]
    if not _cross(over, under):
        return [((*before, under, over, *after), _ONE)]
    return [((*before, under, over, *after), {(0, 0): skein.switched})] + [
        ((*before, *arcs, *after), {(0, 1): sign})
        for arcs, sign in _smoothings(skein, over, under, upward)]


@lru_cache(maxsize=None)
def _ordered(skein: Skein, stack: tuple, upward) -> dict:
    """The stack as a combination of stacks in order of least endpoints."""
    for at in range(len(stack) - 1):
        if stack[at] > stack[at + 1]:
            total: dict = {}
            for terms, factor in _exchanged(skein, stack, at, upward):
                _add_to(total, _ordered(skein, terms, upward), factor)
            return _cleaned(total)
    return {stack: _ONE}


def _without(points, at: int):
    return None if points is None else points[:at] + points[at + 2:]


@lru_cache(maxsize=None)
def _capped(skein: Skein, stack: tuple, at: int, upward) -> dict:
    """The stack with the points ``at`` and ``at + 1`` joined above the line."""
    first = next(k for k, arc in enumerate(stack) if at in arc or at + 1 in arc)
    second = next((k for k in range(first + 1, len(stack))
                   if at in stack[k] or at + 1 in stack[k]), first)

    def moved(p):
        return p - 2 * (p > at)

    if second > first + 1:
        total: dict = {}
        for terms, factor in _exchanged(skein, stack, second - 1, upward):
            _add_to(total, _capped(skein, terms, at, upward), factor)
        return _cleaned(total)
    rest = [tuple(map(moved, arc)) for k, arc in enumerate(stack) if k not in (first, second)]
    if second == first:
        factor = dict(skein.loop) if rest else _ONE
    else:
        over, under = stack[first], stack[second]
        ends = [p for p in over + under if p not in (at, at + 1)]
        rest.insert(first, _arc(*map(moved, ends)))
        # The curl is positive when the overstrand's joined end is clockwise from the other's.
        factor = {(1 if at in over else -1, 0): 1} if _cross(over, under) else _ONE
    total = {}
    _add_to(total, _ordered(skein, tuple(rest), _without(upward, at)), factor)
    return _cleaned(total)


@lru_cache(maxsize=None)
def _cupped(stack: tuple, at: int) -> tuple:
    return tuple(sorted([(at, at + 1)] + [
        tuple(p + 2 * (p >= at) for p in arc) for arc in stack]))


@lru_cache(maxsize=None)
def _turned(skein: Skein, stack: tuple, at: int, upward) -> dict:
    """The stack with ``at`` and ``at + 1`` joined and a new arc put there."""
    return {_cupped(below, at): polynomial
            for below, polynomial in _capped(skein, stack, at, upward).items()}


@lru_cache(maxsize=None)
def _crossed(skein: Skein, stack: tuple, at: int, left_over: bool, upward) -> dict:
    """The stack with its strands at ``at`` and ``at + 1`` crossed; ``upward`` is from below."""
    total: dict = {}
    if skein.bracket:
        # One loop closed here belongs to the bracket; the last cap's own is what is left out.
        turned = _turned(skein, stack, at, upward) if len(stack) > 1 else {
            stack: dict(skein.loop)}
        _add_to(total, {stack: _ONE}, {(1 if left_over else -1, 0): 1})
        _add_to(total, turned, {(-1 if left_over else 1, 0): 1})
        return _cleaned(total)
    left = next(k for k, arc in enumerate(stack) if at in arc)
    right = next(k for k, arc in enumerate(stack) if at + 1 in arc)
    if left == right:
        return {stack: {(-1 if left_over else 1, 0): 1}}
    exchange = {at: at + 1, at + 1: at}
    crossed = tuple(_arc(*(exchange.get(p, p) for p in arc)) for arc in stack)
    above = upward if upward is None else (
        *upward[:at], upward[at + 1], upward[at], *upward[at + 2:])
    stacked = _ordered(skein, crossed, above)
    if (left < right) == left_over:
        return stacked
    _add_to(total, stacked, {(0, 0): skein.switched})
    clockwise, counterclockwise = ((skein.clockwise, skein.counterclockwise) if left_over
                                   else (skein.counterclockwise, skein.clockwise))
    if not skein.oriented or upward[at] == upward[at + 1]:
        _add_to(total, {stack: _ONE}, {(0, 1): clockwise})
    if not skein.oriented or upward[at] != upward[at + 1]:
        _add_to(total, _turned(skein, stack, at, upward), {(0, 1): counterclockwise})
    return _cleaned(total)


def _steps(skein: Skein, morse) -> list:
    """For each piece, the function from a stack to a combination of stacks."""
    levels = morse.directions() if skein.oriented else [None] * len(morse.pieces)
    steps = []
    for (kind, at, *over), upward in zip(morse.pieces, levels):
        if kind == "min":
            steps.append(lambda stack, at=at: {_cupped(stack, at): _ONE})
        elif kind == "max":
            steps.append(lambda stack, at=at, up=upward: _capped(skein, stack, at, up))
        else:
            steps.append(lambda stack, at=at, up=upward, over=over[0]:
                         _crossed(skein, stack, at, over, up))
    return steps


def _bounds(steps: list) -> tuple:
    """Ranges of the two exponents and a bound on the coefficients, over every partial sum."""
    states = {(): (0, 0, 0, 0, 1)}
    seen = [0, 0, 0, 0, 1]
    for step in steps:
        above: dict = {}
        for stack, (low_a, high_a, low_z, high_z, size) in states.items():
            for image, polynomial in step(stack).items():
                powers_a, powers_z = zip(*polynomial)
                low, high, lowest, highest, total = above.get(image, (*[None] * 4, 0))
                found = (low_a + min(powers_a), high_a + max(powers_a),
                         low_z + min(powers_z), high_z + max(powers_z))
                if low is not None:
                    found = (min(low, found[0]), max(high, found[1]),
                             min(lowest, found[2]), max(highest, found[3]))
                above[image] = (*found, total + size * sum(map(abs, polynomial.values())))
        states = above
        for bounds in states.values():
            seen = [min(seen[0], bounds[0]), max(seen[1], bounds[1]),
                    min(seen[2], bounds[2]), max(seen[3], bounds[3]), max(seen[4], bounds[4])]
    return tuple(seen)


def evaluate(skein: Skein, morse) -> dict:
    """The framed polynomial of a knot, one on the round circle: ``{(a, z): coefficient}``."""
    steps = _steps(skein, morse)
    low_a, high_a, low_z, high_z, size = _bounds(steps)
    # A polynomial is one integer with a signed field for each pair of exponents.
    bits = size.bit_length() + 1
    row = (high_z - low_z + 1) * bits
    states = {(): 1 << (-low_a * row - low_z * bits)}
    for step in steps:
        above: dict = {}
        for stack, value in states.items():
            for image, polynomial in step(stack).items():
                total = above.get(image, 0)
                for (a, z), c in polynomial.items():
                    shift = a * row + z * bits
                    term = value << shift if shift >= 0 else value >> -shift
                    total += term if c == 1 else -term if c == -1 else c * term
                above[image] = total
        states = {stack: value for stack, value in above.items() if value}
    if set(states) != {()}:
        raise TetradromeError(f"the {skein.name} scan did not close up to one coefficient.")
    value, result = states[()], {}
    half, full = 1 << (bits - 1), 1 << bits
    for a in range(low_a, high_a + 1):
        for z in range(low_z, high_z + 1):
            field = value & (full - 1)
            if field >= half:
                field -= full
            if field:
                result[a, z] = field
            value = (value - field) >> bits
    if value:
        raise TetradromeError(f"a coefficient of the {skein.name} scan overran its field.")
    return result
