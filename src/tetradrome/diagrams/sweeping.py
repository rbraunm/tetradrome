# SPDX-License-Identifier: Apache-2.0

"""An order in which a line sweeps up a diagram's crossings while cutting few strands.

The engines that read a Morse presentation cost about 2^width, summed over its levels, so the order
decides their cost and nothing else.
"""
from __future__ import annotations

from ..errors import TetradromeError
from .leveling import slots
from .model import PDCode

_BEAM = 12


def _levels(width: int, below: int) -> int:
    """The sum of 2^width over the levels a crossing with ``below`` lower arcs adds."""
    if below == 1:
        return 2 << (width + 2)
    if below == 2:
        return 1 << width
    if below == 3:
        return (1 << width) + (1 << (width - 2))
    return (1 << width) + (1 << (width - 2)) + (1 << (width - 4))


def _swept(pd: PDCode, across: dict, start: int, least: int | None):
    """``(cost, steps)`` of the best order found from crossing ``start``, or None."""
    states = [(4 + 16 + 16, (), frozenset([start]), tuple((start, p) for p in (0, 3, 2, 1)))]
    for _ in range(len(pd) - 1):
        following: dict = {}
        for cost, steps, placed, line in states:
            where = {slot: k for k, slot in enumerate(line)}
            for crossing in {across[slot][0] for slot in line}:
                below = [where[across[crossing, p]] for p in range(4)
                         if across[crossing, p] in where]
                i, p = min(below), len(below)
                s = across[line[i]][1]
                # The lower arcs must sit side by side on the line, turned the right way.
                if any(i + t >= len(line) or across[line[i + t]] != (crossing, (s + t) % 4)
                       for t in range(p)):
                    continue
                total = cost + _levels(len(line), p)
                if least is not None and total >= least:
                    continue
                key = placed | {crossing}
                if key not in following or total < following[key][0]:
                    upper = tuple((crossing, (s - 1 - t) % 4) for t in range(4 - p))
                    following[key] = (total, (steps, (crossing, i, s, p)), key,
                                      line[:i] + upper + line[i + p:])
        if not following:
            return None
        states = sorted(following.values(), key=lambda state: state[0])[:_BEAM]
    cost, nested, _, line = states[0]
    if line:
        raise TetradromeError("the sweep left strands open: the PD code is not a plane diagram.")
    steps = []
    while nested:
        nested, step = nested
        steps.append(step)
    return cost, steps[::-1]


def narrow_sweep(pd: PDCode) -> tuple[int, list]:
    """``(first crossing, steps)`` for a reduced diagram with two or more crossings.

    The line starts as the first crossing's arcs in positions 0, 3, 2, 1. Each step
    ``(crossing, i, s, p)`` meets p arcs, the line's from place i on, at the crossing's positions
    s, s + 1, ...
    """
    across = {}
    for one, other in slots(pd).values():
        across[one], across[other] = other, one
    best = None
    for start in range(len(pd)):
        found = _swept(pd, across, start, None if best is None else best[0])
        if found is not None and (best is None or found[0] < best[0]):
            best = (found[0], start, found[1])
    if best is None:
        raise TetradromeError("no order sweeps the diagram; it is not reduced and plane.")
    return best[1], best[2]
