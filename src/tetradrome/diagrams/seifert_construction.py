# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Seifert circles, crossing signs and genus of a PD code."""
from __future__ import annotations

from dataclasses import dataclass

from .model import PDCode


@dataclass(frozen=True)
class SeifertStructure:
    seifert_circles: int
    crossing_signs: tuple[int, ...]

    @property
    def writhe(self) -> int:
        return sum(self.crossing_signs)

    @property
    def genus(self) -> int:
        n = len(self.crossing_signs)
        return (n - self.seifert_circles + 1) // 2


def seifert_structure(pd: PDCode) -> SeifertStructure:
    n = len(pd)
    if n == 0:
        return SeifertStructure(seifert_circles=1, crossing_signs=())

    edges = 2 * n

    def nxt(e: int) -> int:
        return e % edges + 1

    successor: dict[int, int] = {}
    signs: list[int] = []

    for a, b, c, d in pd:
        if c != nxt(a):
            raise ValueError(
                f"PD crossing {(a, b, c, d)} violates the understrand convention (expected c == a+1)."
            )
        if d == nxt(b):
            over_in, over_out = b, d
        elif b == nxt(d):
            over_in, over_out = d, b
        else:
            raise ValueError(
                f"PD crossing {(a, b, c, d)} has no consistent overstrand orientation."
            )

        successor[a] = over_out
        successor[over_in] = c

        # Counterclockwise: a at 0, b at 90, c at 180, d at 270 degrees. Positive when the
        # overstrand turns counterclockwise onto the understrand.
        position = {a: (1, 0), b: (0, 1), c: (-1, 0), d: (0, -1)}
        ux, uy = position[c][0] - position[a][0], position[c][1] - position[a][1]
        ox, oy = (
            position[over_out][0] - position[over_in][0],
            position[over_out][1] - position[over_in][1],
        )
        signs.append(1 if ox * uy - oy * ux > 0 else -1)

    seen: set[int] = set()
    circles = 0
    for start in range(1, edges + 1):
        if start in seen:
            continue
        circles += 1
        e = start
        while e not in seen:
            seen.add(e)
            e = successor[e]

    return SeifertStructure(seifert_circles=circles, crossing_signs=tuple(signs))
