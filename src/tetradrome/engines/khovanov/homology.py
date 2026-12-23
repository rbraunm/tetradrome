# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

from ...algebra import homology, integral_complex, rational_homology
from ...diagrams.model import PDCode
from .differential import (
    _reduced_generators,
    khovanov_complexes,
    khovanov_complexes_q,
    khovanov_integral_complexes,
)


def khovanov_homology(pd: PDCode) -> dict[tuple[int, int], int]:
    """Unreduced Khovanov homology over F2, as {(i, j): dim Kh^{i,j}}."""
    if not pd:
        return {(0, 1): 1, (0, -1): 1}
    result: dict[tuple[int, int], int] = {}
    for j, cx in khovanov_complexes(pd).items():
        for i, dim in homology(cx).items():
            result[(i, j)] = dim
    return result


def khovanov_homology_q(pd: PDCode) -> dict[tuple[int, int], int]:
    """Unreduced rational Khovanov homology, as {(i, j): dim_Q Kh^{i,j}}."""
    if not pd:
        return {(0, 1): 1, (0, -1): 1}
    result: dict[tuple[int, int], int] = {}
    for j, cx in khovanov_complexes_q(pd).items():
        for i, dim in rational_homology(cx).items():
            result[(i, j)] = dim
    return result


def khovanov_homology_z(pd: PDCode) -> dict[tuple[int, int], tuple]:
    """Unreduced integral Khovanov homology, as {(i, j): (free rank, torsion orders)}."""
    if not pd:
        return {(0, 1): (1, ()), (0, -1): (1, ())}
    result: dict[tuple[int, int], tuple] = {}
    for j, (degrees, differential) in khovanov_integral_complexes(pd).items():
        for i, group in integral_complex.homology(degrees, differential).items():
            result[(i, j)] = group
    return result


def reduced_khovanov_homology(pd: PDCode) -> dict[tuple[int, int], int]:
    """Reduced Khovanov homology over F2, as {(i, j): dim}."""
    if not pd:
        return {(0, 0): 1}
    result: dict[tuple[int, int], int] = {}
    for j, cx in khovanov_complexes(pd, _reduced_generators).items():
        for i, dim in homology(cx).items():
            result[(i, j)] = dim
    return result


def reduced_khovanov_homology_q(pd: PDCode) -> dict[tuple[int, int], int]:
    """Reduced rational Khovanov homology, as {(i, j): dim_Q}."""
    if not pd:
        return {(0, 0): 1}
    result: dict[tuple[int, int], int] = {}
    for j, cx in khovanov_complexes_q(pd, _reduced_generators).items():
        for i, dim in rational_homology(cx).items():
            result[(i, j)] = dim
    return result


def reduced_khovanov_homology_z(pd: PDCode) -> dict[tuple[int, int], tuple]:
    """Reduced integral Khovanov homology, as {(i, j): (free rank, torsion orders)}."""
    if not pd:
        return {(0, 0): (1, ())}
    result: dict[tuple[int, int], tuple] = {}
    for j, (degrees, differential) in khovanov_integral_complexes(pd, _reduced_generators).items():
        for i, group in integral_complex.homology(degrees, differential).items():
            result[(i, j)] = group
    return result
