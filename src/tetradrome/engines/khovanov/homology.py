# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

from ...algebra import homology, rational_homology
from ...diagrams.model import PDCode
from .differential import khovanov_complexes, khovanov_complexes_q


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
