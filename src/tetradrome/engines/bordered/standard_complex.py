# SPDX-License-Identifier: Apache-2.0

"""DHST standard complexes and the phi_j concordance homomorphisms (arXiv:1902.03333).

Every knot Floer complex over F2[U, V]/(UV) is locally equivalent to a unique standard complex
C(a_1, ..., a_n) (Theorem 1.3). phi_j is the signed count of its length-j horizontal arrows
(Definition 7.1). This module builds a standard complex from its sequence and reads phi_j off it;
finding the sequence of a given complex is done by local maps in this package.
"""
from __future__ import annotations

import itertools

from ...errors import TetradromeError
from .knot_complex import KnotComplex


def build_standard(sequence) -> KnotComplex:
    """The standard complex C(a_1, ..., a_n) of a sequence of nonzero integers (Definition 4.3).

    For ``i`` odd the generators x_{i-1}, x_i are joined by a U^|a_i| arrow, for ``i`` even by a
    V^|a_i| arrow; ``a_i > 0`` points x_i -> x_{i-1} and ``a_i < 0`` points x_{i-1} -> x_i. Gradings
    propagate from x_0 = (0, 0) by the knot-complex arrow rule.
    """
    gradings: list = [None] * (len(sequence) + 1)
    gradings[0] = (0, 0)
    arrows = []
    for i, a in enumerate(sequence, start=1):
        if a == 0:
            raise ValueError("a standard complex sequence has only nonzero entries.")
        length = abs(a)
        u, v = (length, 0) if i % 2 else (0, length)
        source, target = (i, i - 1) if a > 0 else (i - 1, i)
        if gradings[source] is not None:
            maslov, alexander = gradings[source]
            gradings[target] = (maslov - 1 + 2 * u, alexander + u - v)
        else:
            maslov, alexander = gradings[target]
            gradings[source] = (maslov + 1 - 2 * u, alexander - u + v)
        arrows.append((source, target, u, v))
    return KnotComplex(tuple(gradings), tuple(arrows))


def phi_from_sequence(sequence) -> dict:
    """phi_j of a standard complex (Definition 7.1): the signed count of length-j U (odd) arrows."""
    phi: dict = {}
    for i, a in enumerate(sequence, start=1):
        if i % 2:
            phi[abs(a)] = phi.get(abs(a), 0) + (1 if a > 0 else -1)
    return {length: count for length, count in phi.items() if count}


# -- Reading the standard complex of an arbitrary knot complex, by local maps (DHST Section 3). --
#
# A knot complex over F2[U, V]/(UV) is locally equivalent to a unique standard complex. We decide
# which one by solving, over F2, for a local map in each direction: a grading-preserving (Maslov
# absolute, Alexander up to one global shift) chain map whose image of the tower generates the
# target's tower. The Maslov grading already is the U-grading, so V raises Alexander and leaves
# Maslov fixed: U^k y sits at (M - 2k, A - k), V^k y sits at (M, A + k).


def _elements_at(complex_: KnotComplex, maslov: int, alexander: int) -> list:
    """The F2 basis of ``complex_`` in a bigrading: ``(generator, 'U'|'V'|'1', power)``."""
    out = []
    for y, (my, ay) in enumerate(complex_.gradings):
        if (my, ay) == (maslov, alexander):
            out.append((y, "1", 0))
        if my > maslov and (my - maslov) % 2 == 0 and ay - (my - maslov) // 2 == alexander:
            out.append((y, "U", (my - maslov) // 2))
        if my == maslov and alexander > ay:
            out.append((y, "V", alexander - ay))
    return out


def _boundary(complex_: KnotComplex, element) -> list:
    """``d(monomial * generator)`` as a list of ``(generator, var, power)`` (mod 2 by the caller)."""
    y, var, k = element
    result = []
    for (s, t, u, v) in complex_.arrows:
        if s != y:
            continue
        if var == "U":
            if not v:
                result.append((t, "U", k + u))
        elif var == "V":
            if not u:
                result.append((t, "V", k + v))
        elif u and not v:
            result.append((t, "U", u))
        elif v and not u:
            result.append((t, "V", v))
        else:
            result.append((t, "1", 0))
    return result


def _times_monomial(u: int, v: int, element):
    """``(U^u V^v) * (generator, var, power)``; exactly one of u, v is nonzero. ``None`` if zero."""
    y, var, k = element
    if not u and not v:
        return element
    if u:
        if var == "U":
            return (y, "U", k + u)
        if var == "1":
            return (y, "U", u)
        return None
    if var == "V":
        return (y, "V", k + v)
    if var == "1":
        return (y, "V", v)
    return None


def _solve(rows, right_hand_side):
    """One F2 solution of the system (rows are index sets), or None if inconsistent."""
    pivots: dict = {}
    for columns, bit in zip(rows, right_hand_side):
        columns = set(columns)
        while columns:
            lead = max(columns)
            if lead not in pivots:
                pivots[lead] = (columns, bit)
                break
            earlier, earlier_bit = pivots[lead]
            columns = columns ^ earlier
            bit ^= earlier_bit
        else:
            if bit:
                return None
    solution: dict = {}
    for lead in sorted(pivots):
        columns, bit = pivots[lead]
        for column in columns:
            if column != lead:
                bit ^= solution.get(column, 0)
        solution[lead] = bit
    return {index for index, value in solution.items() if value}


def _tower(complex_: KnotComplex):
    """``(z, functional)``: a Maslov-0 vertical cycle generating H_0(C/U), and the F2 functional
    on Maslov-0 generators that kills the vertical boundaries and is 1 on ``z``."""
    maslov_zero = [g for g, (m, _) in enumerate(complex_.gradings) if m == 0]
    vertical_out: dict = {}
    for (s, t, u, v) in complex_.arrows:
        if u:
            continue
        vertical_out.setdefault(s, set()).symmetric_difference_update({t})
    boundary_rows = [vertical_out[s] for s, (m, _) in enumerate(complex_.gradings)
                     if m == 1 and s in vertical_out]
    cycle_rows: dict = {}
    for g in maslov_zero:
        for t in vertical_out.get(g, ()):
            cycle_rows.setdefault(t, set()).add(g)
    for pick in maslov_zero:
        z = _solve(list(cycle_rows.values()) + [{pick}], [0] * len(cycle_rows) + [1])
        if z is None:
            continue
        functional = _solve(boundary_rows + [z], [0] * len(boundary_rows) + [1])
        if functional is not None:
            return z, functional
    raise TetradromeError("the complex has no vertical tower at Maslov 0.")


def local_map_exists(source: KnotComplex, target: KnotComplex, shift: int) -> bool:
    """Whether a local map ``source -> target`` exists at Alexander shift ``shift``."""
    unknown: dict = {}
    for x, (mx, ax) in enumerate(source.gradings):
        for element in _elements_at(target, mx, ax + shift):
            unknown[(x, element)] = len(unknown)
    rows = []
    for x, (mx, ax) in enumerate(source.gradings):
        part: dict = {}
        for element in _elements_at(target, mx, ax + shift):
            for image in _boundary(target, element):
                part.setdefault(image, set()).symmetric_difference_update({unknown[(x, element)]})
        for (s, t, u, v) in source.arrows:
            if s != x:
                continue
            mt, at = source.gradings[t]
            for element in _elements_at(target, mt, at + shift):
                image = _times_monomial(u, v, element)
                if image is not None:
                    part.setdefault(image, set()).symmetric_difference_update(
                        {unknown[(t, element)]})
        rows += list(part.values())
    source_cycle, _ = _tower(source)
    _, target_functional = _tower(target)
    locality = {index for (x, (y, var, _)), index in unknown.items()
                if x in source_cycle and var != "U" and y in target_functional}
    return _solve(rows + [locality], [0] * len(rows) + [1]) is not None


def locally_equivalent(a: KnotComplex, b: KnotComplex) -> bool:
    """Whether two knot complexes are locally equivalent (local maps both ways, at ``s`` and ``-s``)."""
    span = range(-8, 9)
    return any(local_map_exists(a, b, s) and local_map_exists(b, a, -s) for s in span)


def _candidate_sequences(bound: int, tau: int):
    """Symmetric sequences (a_i = -a_{n+1-i}) with entries in +-[1, bound], pruned to sum(odd) = tau."""
    yield []
    entries = [x for k in range(1, bound + 1) for x in (k, -k)]
    for half in range(1, bound + 1):
        for first in itertools.product(entries, repeat=half):
            sequence = list(first) + [-x for x in reversed(first)]
            if sum(sequence[0::2]) == tau:
                yield sequence


def standard_sequence(complex_: KnotComplex) -> list:
    """The sequence of the standard complex locally equivalent to ``complex_`` (DHST Theorem 1.3).

    Enumerates symmetric candidates pruned by ``sum_{i odd} a_i = tau`` and returns the one that is
    locally equivalent both ways; raises if none certifies within the genus-sized search bound.
    """
    genus = max((a for _, a in complex_.gradings), default=0)
    tau = complex_.tau()
    bound = max(genus, abs(tau), 1)
    for sequence in _candidate_sequences(bound, tau):
        candidate = build_standard(sequence)
        if locally_equivalent(complex_, candidate):
            return sequence
    raise TetradromeError("no standard complex is locally equivalent to this one within the "
                          "search bound; its phi_j is not determined here.")


def phi(complex_: KnotComplex) -> dict:
    """The DHST phi_j homomorphisms of the knot that ``complex_`` presents, as ``{j: phi_j}``."""
    return phi_from_sequence(standard_sequence(complex_))
