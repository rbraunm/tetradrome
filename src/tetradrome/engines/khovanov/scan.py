# SPDX-License-Identifier: Apache-2.0

"""Khovanov homology by scanning (Bar-Natan, arXiv:math/0606318).

The diagram is read from the bottom up as a Morse presentation. The complex of the part below the
sweep line has crossingless matchings as its objects and dotted cobordisms as its maps; after every
piece each isomorphism among the maps is cancelled, a chain homotopy equivalence. The cube of
resolutions is never built.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from heapq import heappop, heappush

from ...algebra.integer_matrices import smith_diagonal
from ...diagrams.morse import MorseDiagram
from ...errors import TetradromeError
from . import cobordisms as cob


class Ring:
    """The coefficients: the integers (0), the rationals (None), or a prime field."""

    def __init__(self, characteristic):
        self.characteristic = characteristic

    def reduced(self, value):
        return value % self.characteristic if self.characteristic else value

    def inverse(self, value):
        """1 / value, or None when it is not a unit."""
        if self.characteristic is None:
            return Fraction(1, 1) / value if value not in (1, -1) else value
        if self.characteristic == 0:
            return value if value in (1, -1) else None
        return pow(value, -1, self.characteristic)


class ScannedComplex:
    """Objects ``(matching, h, q)`` and maps between them, with every unit cancelled."""

    def __init__(self, ring: Ring, deformed: bool):
        self.ring, self.deformed = ring, deformed
        self.objects: dict = {0: (cob.number(()), 0, 0)}
        self.out: dict = {0: {}}
        self.into: dict = {0: set()}

    def _rebuild(self, objects: dict, maps) -> None:
        """Replace everything; ``maps`` yields ``(source, target, mask, coefficient)`` terms."""
        self.objects = objects
        self.out = {key: {} for key in objects}
        self.into = {key: set() for key in objects}
        reduced = self.ring.reduced
        for source, target, mask, coefficient in maps:
            morphism = self.out[source].setdefault(target, {})
            total = reduced(morphism.get(mask, 0) + coefficient)
            if total:
                morphism[mask] = total
            else:
                morphism.pop(mask, None)
        for source, row in self.out.items():
            for target in [t for t, morphism in row.items() if not morphism]:
                del row[target]
            for target in row:
                self.into[target].add(source)

    def _terms(self):
        for source, row in self.out.items():
            for target, morphism in row.items():
                for mask, coefficient in morphism.items():
                    yield source, target, mask, coefficient

    def cup(self, at: int) -> None:
        objects = {key: (cob.cupped(a, at), h, q) for key, (a, h, q) in self.objects.items()}
        old = self.objects
        self._rebuild(objects, [
            (s, t, cob.cupped_mask(old[s][0], old[t][0], at, mask), c)
            for s, t, mask, c in self._terms()])

    def cap(self, at: int) -> None:
        old = self.objects
        objects = {(key, k): (cob.capped(a, at), h, q + shift)
                   for key, (a, h, q) in old.items()
                   for k, shift in enumerate(cob.variants(a, at))}
        maps = [((s, i), (t, j), new, c * factor)
                for s, t, mask, c in self._terms()
                for i, j, new, factor in cob.capped_morphism(old[s][0], old[t][0], at, mask,
                                                             self.deformed)]
        self._renumbered(objects, maps)

    def cross(self, at: int, over: bool) -> None:
        """A crossing; ``over`` when the strand from the lower left passes over."""
        old = self.objects
        # The 0-smoothing keeps the strands upright exactly when ``over``.
        upright, turned = (0, 1) if over else (1, 0)
        objects = {(key, "u"): (a, h + upright, q + upright) for key, (a, h, q) in old.items()}
        for key, (a, h, q) in old.items():
            for k, shift in enumerate(cob.variants(a, at)):
                objects[key, k] = (cob.turned(a, at), h + turned, q + turned + shift)
        maps = []
        sign_upright, sign_turned = (-1 if upright else 1), (-1 if turned else 1)
        for s, t, mask, c in self._terms():
            maps.append(((s, "u"), (t, "u"), mask, c * sign_upright))
            for i, j, new, factor in cob.turned_morphism(old[s][0], old[t][0], at, mask,
                                                         self.deformed):
                maps.append(((s, i), (t, j), new, c * factor * sign_turned))
        for key, (a, _, _) in old.items():
            if over:
                maps += [((key, "u"), (key, k), mask, c)
                         for k, mask, c in cob.saddle(a, at, self.deformed)]
            else:
                maps += [((key, k), (key, "u"), mask, c) for k, mask, c in cob.saddle_back(a, at)]
        self._renumbered(objects, maps)

    def _renumbered(self, objects, maps) -> None:
        name = {key: number for number, key in enumerate(objects)}
        self._rebuild({name[key]: value for key, value in objects.items()},
                      ((name[s], name[t], mask, c) for s, t, mask, c in maps))

    def _unit(self, source, target):
        """The inverse of the map when it is a unit times an identity, else None."""
        morphism = self.out[source][target]
        if 0 not in morphism:
            return None
        (a, _, q), (b, _, onward) = self.objects[source], self.objects[target]
        if a != b or q != onward:
            return None
        return self.ring.inverse(morphism[0])

    def cancel(self) -> None:
        """Cancel units until none is left, the one that adds the fewest maps first."""
        out, into = self.out, self.into
        waiting: list = []

        def consider(source):
            row, best = out[source], None
            for target in row:
                if self._unit(source, target) is not None:
                    cost = (len(row) - 1) * (len(into[target]) - 1)
                    if best is None or cost < best[0]:
                        best = cost, source, target
            if best is not None:
                heappush(waiting, best)

        for source in self.objects:
            consider(source)
        while waiting:
            cost, source, target = heappop(waiting)
            if source not in self.objects:
                continue
            inverse = self._unit(source, target) if target in out[source] else None
            if inverse is None or (len(out[source]) - 1) * (len(into[target]) - 1) > cost:
                consider(source)
                continue
            for changed in self._cancel(source, target, inverse):
                consider(changed)

    def _cancel(self, source, target, inverse) -> list:
        """Remove source -> target and correct the maps around it; returns the changed sources."""
        out, into, objects = self.out, self.into, self.objects
        middle = objects[target][0]
        onward = [(t, objects[t][0], tuple(morphism.items()))
                  for t, morphism in out[source].items() if t != target]
        backward = [(s, tuple(out[s][target].items())) for s in into[target] if s != source]
        self._remove(target)
        self._remove(source)
        reduced, deformed, over_f2 = self.ring.reduced, self.deformed, self.ring.characteristic == 2
        for s, first in backward:
            a, row = objects[s][0], out[s]
            for t, c, second in onward:
                table = cob.compositions(a, middle, c, deformed)
                morphism = row.get(t)
                fresh = morphism is None
                if fresh:
                    morphism = {}
                for f, x in first:
                    for g, y in second:
                        if over_f2:
                            for mask, z in table[f, g]:
                                if z & 1:
                                    if mask in morphism:
                                        del morphism[mask]
                                    else:
                                        morphism[mask] = 1
                            continue
                        factor = -x * y * inverse
                        for mask, z in table[f, g]:
                            total = reduced(morphism.get(mask, 0) + factor * z)
                            if total:
                                morphism[mask] = total
                            else:
                                morphism.pop(mask, None)
                if morphism:
                    if fresh:
                        row[t] = morphism
                        into[t].add(s)
                elif not fresh:
                    del row[t]
                    into[t].discard(s)
        return [s for s, _ in backward]

    def _remove(self, key) -> None:
        for t in self.out.pop(key):
            self.into[t].discard(key)
        for s in self.into.pop(key):
            del self.out[s][key]
        del self.objects[key]

    def keep(self, low: int, high: int) -> None:
        """Drop the objects outside these homological degrees.

        The homology is then right in the degrees strictly between, and only there.
        """
        for key in [key for key, (_, h, _) in self.objects.items() if not low <= h <= high]:
            self._remove(key)

    def check(self) -> None:
        """Raise unless d^2 = 0."""
        for source, row in self.out.items():
            a = self.objects[source][0]
            total: dict = defaultdict(int)
            for middle, first in row.items():
                b = self.objects[middle][0]
                for target, second in self.out[middle].items():
                    table = cob.compositions(a, b, self.objects[target][0], self.deformed)
                    for f, x in first.items():
                        for g, y in second.items():
                            for mask, z in table[f, g]:
                                total[target, mask] += x * y * z
            if any(self.ring.reduced(value) for value in total.values()):
                raise TetradromeError("d^2 is not zero in the scanned complex.")


# d^2 = 0 is checked after every piece while the complex has at most this many maps, and at the end.
# Beyond it the check would cost more than the calculation.
_CHECKED_MAPS = 20_000


def scanned(morse: MorseDiagram, characteristic, *, deformed: bool = False,
            open_ends: bool = False, degree: int | None = None) -> ScannedComplex:
    """The complex of ``morse``, graded as the knot's.

    ``open_ends`` leaves out the last cap. With ``degree`` only the homology in that homological
    degree is right, and everything that cannot reach it or its neighbours is dropped on the way.
    """
    complex_ = ScannedComplex(Ring(characteristic), deformed)
    pieces = morse.pieces[:-1] if open_ends else morse.pieces
    positive, negative = morse.crossing_signs()
    left = positive + negative
    for piece in pieces:
        if piece[0] == "min":
            complex_.cup(piece[1])
        elif piece[0] == "max":
            complex_.cap(piece[1])
        else:
            complex_.cross(piece[1], piece[2])
            left -= 1
            if degree is not None:
                # Each crossing to come raises h by 0 or 1.
                complex_.keep(negative + degree - 1 - left, negative + degree + 1)
        complex_.cancel()
        if sum(map(len, complex_.out.values())) <= _CHECKED_MAPS:
            complex_.check()
    complex_.check()
    complex_.objects = {key: (a, h - negative, q + positive - 2 * negative)
                        for key, (a, h, q) in complex_.objects.items()}
    return complex_


def _scalars(complex_: ScannedComplex, reduced: bool) -> None:
    """Keep the undotted part of every map: all of it, or the reduced theory's when cut open."""
    if any(len(cob.points(a)) != 2 * reduced for a, _, _ in complex_.objects.values()):
        raise TetradromeError("the complex is not finished.")
    if reduced:
        complex_._rebuild(dict(complex_.objects),
                          [term for term in complex_._terms() if term[2] == 0])


def khovanov_ranks(morse: MorseDiagram, characteristic, *, reduced: bool = False) -> dict:
    """``{(h, q): dimension}`` over the rationals (None) or a prime field."""
    complex_ = scanned(morse, characteristic, open_ends=reduced)
    _scalars(complex_, reduced)
    if any(complex_.out.values()):
        raise TetradromeError("a finished complex over a field still has maps.")
    ranks: dict = defaultdict(int)
    for _, h, q in complex_.objects.values():
        ranks[h, q] += 1
    return dict(ranks)


def _prime_powers(n: int) -> list:
    powers, prime = [], 2
    while n > 1:
        power = 1
        while n % prime == 0:
            n //= prime
            power *= prime
        if power > 1:
            powers.append(power)
        prime += 1
    return powers


def integral_khovanov(morse: MorseDiagram, *, reduced: bool = False) -> dict:
    """``{(h, q): (free rank, torsion orders)}`` over the integers, the orders prime powers."""
    complex_ = scanned(morse, 0, open_ends=reduced)
    _scalars(complex_, reduced)
    members: dict = defaultdict(list)
    for key, (_, h, q) in complex_.objects.items():
        members[h, q].append(key)
    rank, torsion = defaultdict(int), {}
    for (h, q), sources in members.items():
        targets = members.get((h + 1, q), [])
        if targets:
            place = {key: number for number, key in enumerate(targets)}
            rows = [[0] * len(targets) for _ in sources]
            for row, source in zip(rows, sources):
                for target, morphism in complex_.out[source].items():
                    row[place[target]] = morphism[0]
            factors = smith_diagonal(rows)
            rank[h, q] = len(factors)
            torsion[h + 1, q] = tuple(sorted(
                power for factor in factors for power in _prime_powers(factor)))
    groups = {}
    for (h, q), keys in members.items():
        free = len(keys) - rank[h, q] - rank[h - 1, q]
        orders = torsion.get((h, q), ())
        if free or orders:
            groups[h, q] = (free, orders)
    return groups


def bar_natan(morse: MorseDiagram, characteristic, *, reduced: bool = True,
              degree: int | None = None) -> tuple:
    """Bar-Natan homology over F[h], as ``(towers, torsion)``.

    ``towers`` are the ``(h, q)`` of the free generators; ``torsion`` counts summands F[h] / h^k by
    ``(h, q, k)``, graded where they are generated. With ``degree``, only that degree is right.
    """
    complex_ = scanned(morse, characteristic, deformed=True, open_ends=reduced, degree=degree)
    _scalars(complex_, reduced)
    objects, out = complex_.objects, complex_.out
    torsion: dict = defaultdict(int)

    def power(source, target):
        return (objects[target][2] - objects[source][2]) // 2

    # The least power of h divides every other, so the pair it joins splits off.
    waiting = {(source, target) for source, row in out.items() for target in row}
    while waiting:
        source, target = min(waiting, key=lambda pair: (power(*pair), pair))
        (_, h, q), k = objects[target], power(source, target)
        torsion[h, q, k] += 1
        touched = {s for s in complex_.into[target]}
        complex_._cancel(source, target, complex_.ring.inverse(out[source][target][0]))
        waiting = {pair for pair in waiting if pair[0] in out and pair[1] in out[pair[0]]}
        waiting |= {(s, t) for s in touched if s in out for t in out[s]}
    towers = sorted((h, q) for _, h, q in objects.values())
    return tuple(towers), dict(torsion)


def rasmussen_s(morse: MorseDiagram, characteristic=None) -> int:
    """Rasmussen's s over the rationals, or its analogue over a prime field."""
    towers = [q for h, q in bar_natan(morse, characteristic, degree=0)[0] if h == 0]
    if len(towers) != 1:
        raise TetradromeError(f"reduced Bar-Natan homology of a knot is free of rank one in "
                              f"degree 0, not of rank {len(towers)}.")
    return towers[0]
