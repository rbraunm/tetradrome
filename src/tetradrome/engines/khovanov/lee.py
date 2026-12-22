# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Lee deformation of Khovanov homology over Q."""
from __future__ import annotations

from ...algebra import RationalComplex, rational_homology
from ...diagrams.model import PDCode
from .differential import _edge_sign, _edge_targets, _enumerate_generators


def _multiply_lee(s1: int, s2: int) -> int:
    """Lee multiplication: x.x = 1 (the deformation), never zero."""
    return 1 if s1 == s2 else -1     # +.+ = -.- = + ;  +.- = -.+ = -


def _comultiply_lee(s: int) -> tuple[tuple[int, int], ...]:
    """Lee comultiplication; D(x) gains the 1(x)1 term over Khovanov."""
    if s == 1:
        return ((1, -1), (-1, 1))        # + -> +(x)- + -(x)+
    return ((-1, -1), (1, 1))            # - -> -(x)- + +(x)+


def _assemble_lee(pd: PDCode):
    """Build the Lee complex data graded by homological degree i."""
    resolved, gens = _enumerate_generators(pd)
    by_i: dict[int, list] = {}
    index: dict[tuple, tuple[int, int]] = {}
    labeling_of: dict[tuple, dict] = {}
    qdeg: dict[int, list[int]] = {}
    for i, j, _state, labeling, key in gens:
        bucket = by_i.setdefault(i, [])
        index[key] = (i, len(bucket))
        bucket.append(key)
        labeling_of[key] = labeling
        qdeg.setdefault(i, []).append(j)

    dims = {i: len(keys) for i, keys in by_i.items()}
    maps: dict[int, list[dict[int, int]]] = {}
    for i, keys in by_i.items():
        columns: list[dict[int, int]] = []
        for key in keys:
            state, _ = key
            col: dict[int, int] = {}
            for c, s2, lab2 in _edge_targets(
                state, labeling_of[key], resolved,
                multiply=_multiply_lee, comultiply=_comultiply_lee,
            ):
                i2, pos2 = index[(s2, frozenset(lab2.items()))]
                if i2 != i + 1:
                    raise RuntimeError(f"Lee differential left its grading: {i} -> {i2}.")
                col[pos2] = col.get(pos2, 0) + _edge_sign(state, c)
            columns.append({r: v for r, v in col.items() if v})
        maps[i] = columns
    return dims, maps, qdeg


def lee_complex(pd: PDCode) -> RationalComplex:
    """The Lee complex over Q, graded by i alone: the deformation breaks the quantum grading."""
    dims, maps, _qdeg = _assemble_lee(pd)
    return RationalComplex(dims, maps)


def lee_complex_graded(pd: PDCode) -> tuple[RationalComplex, dict[int, list[int]]]:
    """The Lee complex and qdeg[i][position], each generator's quantum degree."""
    dims, maps, qdeg = _assemble_lee(pd)
    return RationalComplex(dims, maps), qdeg


def lee_homology(pd: PDCode) -> dict[int, int]:
    """Lee homology over Q as {i: dim}."""
    if not pd:
        return {0: 2}
    return rational_homology(lee_complex(pd))


def lee_dimension_check(pd: PDCode, components: int) -> dict[int, int]:
    """Lee homology ``{i: dim}`` over Q, verified to have total dimension ``2 ** components``."""
    homology = lee_homology(pd)
    total = sum(homology.values())
    if total != 2 ** components:
        raise ValueError(f"Lee homology has dimension {total}, not 2^{components} = "
                         f"{2 ** components}: the diagram is not a {components}-component link.")
    return homology
