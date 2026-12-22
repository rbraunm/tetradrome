# SPDX-License-Identifier: Apache-2.0

"""Knots outside KnotInfo's tables that the literature uses, with where each diagram comes from."""
from __future__ import annotations

from dataclasses import dataclass

from . import knots
from .diagrams import NormalizedDiagram
from .errors import UnknownKnot


@dataclass(frozen=True)
class CatalogKnot:
    name: str
    about: str
    source: str
    pd_code: tuple


_PICCIRILLO = CatalogKnot(
    "piccirillo_conway_sibling",
    "The knot K' with the 0-trace of the Conway knot.",
    "Traced from the figure of K' in L. Piccirillo, The Conway knot is not slice, Annals of "
    "Mathematics 191 (2020), arXiv:1808.02923. Its rational Khovanov homology is the one computed "
    "there, and SnapPy finds an isometry from its 0-surgery to the Conway knot's.",
    (
    (2, 15, 3, 16), (1, 37, 2, 36), (3, 53, 4, 52), (33, 5, 34, 4), (18, 5, 19, 6),
    (49, 7, 50, 6), (7, 24, 8, 25), (8, 44, 9, 43), (10, 78, 11, 77), (9, 100, 10, 101),
    (80, 12, 81, 11), (12, 30, 13, 29), (92, 13, 93, 14), (65, 15, 66, 14), (35, 17, 36, 16),
    (17, 51, 18, 50), (19, 63, 20, 62), (20, 95, 21, 96), (46, 22, 47, 21), (97, 22, 98, 23),
    (60, 24, 61, 23), (25, 43, 26, 42), (27, 77, 28, 76), (28, 81, 29, 82), (26, 101, 27, 102),
    (55, 30, 56, 31), (32, 63, 33, 64), (31, 95, 32, 94), (34, 51, 35, 52), (66, 37, 67, 38),
    (91, 39, 92, 38), (40, 75, 41, 76), (39, 83, 40, 82), (41, 103, 42, 102), (59, 44, 60, 45),
    (98, 46, 99, 45), (48, 61, 49, 62), (47, 97, 48, 96), (64, 53, 65, 54), (93, 55, 94, 54),
    (79, 56, 80, 57), (57, 78, 58, 79), (58, 100, 59, 99), (90, 68, 91, 67), (68, 110, 69, 109),
    (69, 89, 70, 88), (107, 71, 108, 70), (86, 72, 87, 71), (72, 106, 73, 105), (73, 85, 74, 84),
    (103, 75, 104, 74), (104, 83, 105, 84), (85, 106, 86, 107), (108, 87, 109, 88),
    (89, 110, 90, 1),
    ),
)

_K14N19265 = CatalogKnot(
    "14n19265",
    "Rasmussen's s is 0 over the rationals and -2 over F2.",
    "Thistlethwaite's table, the diagram in SnapPy 3.3.2; the values are in arXiv:2610.37595, "
    "Table 2.",
    (
        (4, 2, 5, 1), (2, 17, 3, 18), (16, 3, 17, 4), (5, 10, 6, 11), (13, 6, 14, 7),
        (26, 8, 27, 7), (8, 26, 9, 25), (9, 14, 10, 15), (22, 12, 23, 11), (12, 22, 13, 21),
        (18, 16, 19, 15), (19, 24, 20, 25), (27, 20, 28, 21), (23, 28, 24, 1),
    ),
)

_KNOTS = {knot.name: knot for knot in (_PICCIRILLO, _K14N19265)}

# {h: {q: rank}} of the rational Khovanov homology of K' in the source of arXiv:1808.02923.
PICCIRILLO_KHOVANOV = {
    -3: {-5: 1},
    -2: {-3: 2, -1: 1},
    -1: {1: 2},
    0: {-1: 1, 1: 2, 3: 1},
    1: {1: 2, 3: 3, 5: 1},
    2: {3: 3, 5: 3, 7: 2},
    3: {5: 3, 7: 3, 9: 1},
    4: {5: 2, 7: 3, 9: 3},
    5: {7: 3, 9: 5, 11: 3},
    6: {9: 3, 11: 5, 13: 3},
    7: {9: 1, 11: 4, 13: 4, 15: 2},
    8: {11: 2, 13: 5, 15: 4, 17: 1},
    9: {13: 4, 15: 5, 17: 4},
    10: {13: 1, 15: 3, 17: 6, 19: 3},
    11: {15: 2, 17: 4, 19: 4, 21: 2},
    12: {15: 1, 17: 2, 19: 6, 21: 3, 23: 1},
    13: {17: 1, 19: 4, 21: 4, 23: 4},
    14: {19: 1, 21: 4, 23: 4, 25: 2},
    15: {19: 1, 21: 3, 23: 3, 25: 3, 27: 1},
    16: {21: 1, 23: 4, 25: 5, 27: 2},
    17: {23: 2, 25: 3, 27: 4, 29: 2},
    18: {25: 2, 27: 4, 29: 2, 31: 1},
    19: {25: 1, 27: 2, 29: 4, 31: 2},
    20: {27: 1, 29: 4, 31: 3, 33: 2},
    21: {29: 1, 31: 2, 33: 3, 35: 1},
    22: {31: 2, 33: 2, 35: 1},
    23: {31: 1, 33: 1, 35: 3, 37: 1},
    24: {33: 1, 35: 2, 37: 1, 39: 1},
    25: {35: 1, 37: 2, 39: 1},
    26: {35: 1, 37: 1, 39: 1, 41: 1},
    27: {39: 2, 41: 1},
    28: {39: 1, 41: 1, 43: 1},
    29: {41: 1, 43: 1, 45: 1},
    30: {45: 1},
    31: {45: 1},
    32: {49: 1},
}


def names() -> list[str]:
    return sorted(_KNOTS)


def entry(name: str) -> CatalogKnot:
    if name not in _KNOTS:
        raise UnknownKnot(f"{name!r} is not in the catalog; it has {names()}.")
    return _KNOTS[name]


def get(name: str) -> NormalizedDiagram:
    return knots.from_pd(entry(name).pd_code)
