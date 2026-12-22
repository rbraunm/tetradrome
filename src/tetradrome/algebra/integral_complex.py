# SPDX-License-Identifier: Apache-2.0

"""Homology of a finite complex of free abelian groups."""
from __future__ import annotations

from .integer_matrices import smith_diagonal


def prime_powers(n: int) -> list:
    """The orders of the primary summands of Z / n."""
    powers, prime = [], 2
    while n > 1:
        power = 1
        while n % prime == 0:
            n, power = n // prime, power * prime
        if power > 1:
            powers.append(power)
        prime += 1
    return powers


def _cancelled(degrees: dict, out: dict) -> tuple[dict, dict]:
    """A homotopy equivalent complex in which no entry is 1 or -1."""
    into: dict = {}
    for source, row in out.items():
        for target in row:
            into.setdefault(target, set()).add(source)
    waiting = list(out)
    while waiting:
        source = waiting.pop()
        row = out.get(source)
        if not row:
            continue
        units = [target for target, c in row.items() if c in (1, -1)]
        if not units:
            continue
        target = min(units, key=lambda t: len(into[t]))
        unit = row[target]
        for other in list(into[target]):
            if other == source:
                continue
            factor = out[other][target] * unit
            changed = out[other]
            for beyond, c in row.items():
                value = changed.get(beyond, 0) - factor * c
                if value:
                    changed[beyond] = value
                    into[beyond].add(other)
                else:
                    changed.pop(beyond, None)
                    into[beyond].discard(other)
            waiting.append(other)
        for gone in (source, target):
            for beyond in out.pop(gone, {}):
                into[beyond].discard(gone)
            for before in into.pop(gone, ()):
                out[before].pop(gone, None)
            del degrees[gone]
    return degrees, out


def homology(degrees: dict, differential: dict) -> dict:
    """``{degree: (free rank, orders of the primary summands)}``, trivial groups left out.

    ``degrees`` gives each generator's degree and ``differential`` its image, ``{target: c}``, one
    degree up.
    """
    degrees, out = _cancelled(dict(degrees),
                              {source: dict(row) for source, row in differential.items() if row})
    members: dict = {}
    for generator, degree in degrees.items():
        members.setdefault(degree, []).append(generator)
    rank, torsion = {}, {}
    for degree, sources in members.items():
        place = {target: k for k, target in enumerate(members.get(degree + 1, []))}
        rows = []
        for source in sources:
            row = [0] * len(place)
            for target, c in out.get(source, {}).items():
                row[place[target]] = c
            rows.append(row)
        factors = smith_diagonal(rows) if place else []
        rank[degree] = len(factors)
        torsion[degree + 1] = tuple(sorted(
            power for factor in factors for power in prime_powers(factor)))
    groups = {}
    for degree, generators in members.items():
        free = len(generators) - rank[degree] - rank.get(degree - 1, 0)
        orders = torsion.get(degree, ())
        if free or orders:
            groups[degree] = (free, orders)
    return groups
