# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The Khovanov differential, assembled into one complex per quantum grading."""
from __future__ import annotations

import itertools

from ...algebra import GradedComplex, RationalComplex
from ...diagrams.model import PDCode
from ..cube import resolve, states
from .gradings import crossing_counts


def _multiply(s1: int, s2: int) -> int | None:
    """Frobenius multiplication m(s1, s2); None is the zero element (x . x)."""
    if s1 == 1 and s2 == 1:
        return 1            # 1 . 1 = 1
    if s1 == -1 and s2 == -1:
        return None         # x . x = 0
    return -1               # 1 . x = x . 1 = x


def _comultiply(s: int) -> tuple[tuple[int, int], ...]:
    """Frobenius comultiplication D(s), as the terms (label1, label2)."""
    if s == 1:
        return ((1, -1), (-1, 1))   # 1 -> 1(x)x + x(x)1
    return ((-1, -1),)              # x -> x(x)x


def _edge_sign(state, c: int) -> int:
    return -1 if (sum(state[:c]) & 1) else 1


def _edge_targets(state, labeling, resolved, *, multiply=_multiply, comultiply=_comultiply):
    """Apply the differential along every 0 -> 1 edge from `state`."""
    n = len(state)
    A = set(resolved[state])
    for c in range(n):
        if state[c] == 1:
            continue
        s2 = state[:c] + (1,) + state[c + 1:]
        B = set(resolved[s2])
        spectators = A & B
        a_only, b_only = A - B, B - A
        carried = {circ: labeling[circ] for circ in spectators}
        if len(B) == len(A) - 1:
            c1, c2 = tuple(a_only)
            (merged,) = tuple(b_only)
            label = multiply(labeling[c1], labeling[c2])
            if label is None:
                continue
            yield c, s2, {**carried, merged: label}
        elif len(B) == len(A) + 1:
            (split,) = tuple(a_only)
            c1, c2 = tuple(b_only)
            for l1, l2 in comultiply(labeling[split]):
                yield c, s2, {**carried, c1: l1, c2: l2}
        else:
            raise RuntimeError(
                f"edge at crossing {c} changed the circle count by {len(B) - len(A)} "
                f"(a single smoothing change must merge or split, i.e. +/-1)."
            )


def _enumerate_generators(pd: PDCode):
    """``(resolved, gens)``: circles by state, and (i, j, state, labeling, key) per generator."""
    if not pd:
        raise ValueError(
            "Khovanov cube on an empty diagram. The crossingless unknot is handled at "
            "the invariant level, not in the cube."
        )
    n_plus, n_minus = crossing_counts(pd)
    resolved = {state: resolve(pd, state) for state in states(len(pd))}
    gens = []
    for state, circles in resolved.items():
        s = sum(state)
        i = s - n_minus
        for bits in itertools.product((1, -1), repeat=len(circles)):
            labeling = dict(zip(circles, bits))
            j = sum(bits) + s + n_plus - 2 * n_minus
            key = (state, frozenset(labeling.items()))
            gens.append((i, j, state, labeling, key))
    return resolved, gens


def _basepoint_arc(pd: PDCode) -> int:
    """A fixed arc to base the reduced theory at; a knot's reduced homology is basepoint-free, and
    for a link this is the arc of least label (one chosen component)."""
    return min(arc for crossing in pd for arc in crossing)


def _reduced_generators(pd: PDCode):
    """Reduced generators: the basepoint circle labelled x, with q shifted up by one so the unknot
    sits at q = 0. The differential preserves this subcomplex (x stays x under merge and split)."""
    base = _basepoint_arc(pd)
    n_plus, n_minus = crossing_counts(pd)
    resolved = {state: resolve(pd, state) for state in states(len(pd))}
    gens = []
    for state, circles in resolved.items():
        s = sum(state)
        i = s - n_minus
        on_base = next(index for index, circle in enumerate(circles) if base in circle)
        for bits in itertools.product((1, -1), repeat=len(circles)):
            if bits[on_base] != -1:
                continue
            labeling = dict(zip(circles, bits))
            j = sum(bits) + s + n_plus - 2 * n_minus + 1
            key = (state, frozenset(labeling.items()))
            gens.append((i, j, state, labeling, key))
    return resolved, gens


def _raw_differential(pd: PDCode, generators=_enumerate_generators):
    """Generators by (i, j), and each one's targets as (target_index, crossing) pairs."""
    resolved, gens = generators(pd)
    by_grading: dict[tuple[int, int], list] = {}
    index: dict[tuple, tuple[int, int, int]] = {}
    labeling_of: dict[tuple, dict] = {}
    for i, j, _state, labeling, key in gens:
        bucket = by_grading.setdefault((i, j), [])
        index[key] = (i, j, len(bucket))
        bucket.append(key)
        labeling_of[key] = labeling

    raw: dict[tuple, list[tuple[int, int]]] = {}
    for (i, j), keys in by_grading.items():
        for key in keys:
            state, _ = key
            pairs: list[tuple[int, int]] = []
            for c, s2, lab2 in _edge_targets(state, labeling_of[key], resolved):
                i2, j2, idx2 = index[(s2, frozenset(lab2.items()))]
                if i2 != i + 1 or j2 != j:
                    raise RuntimeError(
                        f"differential left its grading: ({i},{j}) -> ({i2},{j2})."
                    )
                pairs.append((idx2, c))
            raw[key] = pairs
    return by_grading, raw


def _quantum_gradings(by_grading) -> list[int]:
    return sorted({j for (_i, j) in by_grading})


def khovanov_complexes(pd: PDCode, generators=_enumerate_generators) -> dict[int, GradedComplex]:
    """The Khovanov complex over F2, by quantum grading."""
    by_grading, raw = _raw_differential(pd, generators)
    complexes: dict[int, GradedComplex] = {}
    for j in _quantum_gradings(by_grading):
        i_values = sorted(i for (i, jj) in by_grading if jj == j)
        dims = {i: len(by_grading[(i, j)]) for i in i_values}
        maps: dict[int, list[frozenset[int]]] = {}
        for i in i_values:
            columns: list[frozenset[int]] = []
            for key in by_grading[(i, j)]:
                acc: set[int] = set()
                for idx2, _c in raw[key]:
                    acc ^= {idx2}
                columns.append(frozenset(acc))
            maps[i] = columns
        complexes[j] = GradedComplex(dims, maps)
    return complexes


def khovanov_complexes_q(pd: PDCode, generators=_enumerate_generators) -> dict[int, RationalComplex]:
    """The Khovanov complex over Q, by quantum grading."""
    by_grading, raw = _raw_differential(pd, generators)
    complexes: dict[int, RationalComplex] = {}
    for j in _quantum_gradings(by_grading):
        i_values = sorted(i for (i, jj) in by_grading if jj == j)
        dims = {i: len(by_grading[(i, j)]) for i in i_values}
        maps: dict[int, list[dict[int, int]]] = {}
        for i in i_values:
            columns: list[dict[int, int]] = []
            for key in by_grading[(i, j)]:
                state, _ = key
                col: dict[int, int] = {}
                for idx2, c in raw[key]:
                    col[idx2] = col.get(idx2, 0) + _edge_sign(state, c)
                columns.append({r: v for r, v in col.items() if v})
            maps[i] = columns
        complexes[j] = RationalComplex(dims, maps)
    return complexes


def khovanov_integral_complexes(pd: PDCode, generators=_enumerate_generators) -> dict[int, tuple[dict, dict]]:
    """Per quantum grading j, the integral Khovanov complex as ``(degrees, differential)`` for
    ``algebra.integral_complex.homology``: ``degrees`` maps each generator to its homological
    grading i, and ``differential`` maps a generator to ``{target: signed coefficient}``."""
    by_grading, raw = _raw_differential(pd, generators)
    complexes: dict[int, tuple[dict, dict]] = {}
    for j in _quantum_gradings(by_grading):
        i_values = sorted(i for (i, jj) in by_grading if jj == j)
        degrees = {key: i for i in i_values for key in by_grading[(i, j)]}
        differential: dict = {}
        for i in i_values:
            targets = by_grading.get((i + 1, j), [])
            for key in by_grading[(i, j)]:
                state, _ = key
                column: dict = {}
                for idx2, c in raw[key]:
                    target = targets[idx2]
                    column[target] = column.get(target, 0) + _edge_sign(state, c)
                row = {target: value for target, value in column.items() if value}
                if row:
                    differential[key] = row
        complexes[j] = (degrees, differential)
    return complexes
