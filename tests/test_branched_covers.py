# SPDX-License-Identifier: Apache-2.0

from math import prod

import pytest

from tetradrome import invariants, knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.reduction import reduced
from tetradrome.invariants import seifert
from tetradrome.invariants.branched_covers import cover_homology

NAMES = [row["name"] for row in ki.rows()[1:2977:30]] + ["8_18", "9_35", "9_40", "10_99", "12a_1202"]


def _matrix(knot):
    return seifert.nonsingular(seifert.seifert_matrix_from_pd(reduced(knot.pd_code)))


@pytest.mark.parametrize("name", NAMES)
def test_torsion_numbers_are_knotinfo_s(name):
    value = invariants.compute(knots.from_name(name), "torsion_numbers", validate="soft").value
    assert value == ki.known_answer(name, "torsion_numbers")
    assert prod(value[2]) == ki.known_answer(name, "determinant")


def test_the_trefoil_s_covers():
    # Lens space L(3, 1), the quaternion space, ..., and a cover with infinite homology at 6.
    matrix = _matrix(knots.from_name("3_1"))
    assert [cover_homology(matrix, n) for n in range(2, 8)] == [(3,), (2, 2), (3,), (), (0, 0), ()]
    # The covers of a torus knot repeat with period 6.
    assert cover_homology(matrix, 13) == ()


def test_a_sum_s_cover_is_the_sum_of_the_covers():
    one, other = knots.from_name("3_1"), knots.from_name("4_1")
    summed = _matrix(knots.connected_sum(one, other))
    for sheets in (2, 3, 4):
        assert prod(cover_homology(summed, sheets)) == prod(
            cover_homology(_matrix(one), sheets) + cover_homology(_matrix(other), sheets))


def test_a_knot_with_the_unknot_s_polynomial_has_homology_spheres():
    assert set(ki.known_answer("11n_34", "torsion_numbers").values()) == {()}
    assert cover_homology(_matrix(knots.from_name("11n_34")), 5) == ()
