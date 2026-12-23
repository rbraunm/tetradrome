# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.diagrams.build import from_name
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines.khovanov.homology import khovanov_homology, khovanov_homology_z
from tetradrome.engines.khovanov.steenrod import SteenrodCube, sq1_ranks


def _bockstein_ranks(pd) -> dict:
    """rank Sq^1 at (i,j) = #order-2 torsion summands in Kh^{i+1,j}_Z (Sq^1 = r . beta)."""
    out: dict = {}
    for (i, j), (_free, torsion) in khovanov_homology_z(pd).items():
        twos = sum(1 for order in torsion if order == 2)
        if twos:
            out[(i - 1, j)] = twos
    return out


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2", "6_1", "6_2", "6_3", "7_4", "8_19"])
def test_sq1_is_the_integral_bockstein(name):
    # Sq^1 is the mod-2 Bockstein, so its rank in each bidegree is the order-2 torsion one grading up
    # in the integral Khovanov homology -- an independent ground truth.
    pd = from_name(name).pd_code
    assert sq1_ranks(pd) == _bockstein_ranks(pd)


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2", "6_2"])
def test_the_steenrod_cocycle_basis_matches_khovanov_homology(name):
    pd = from_name(name).pd_code
    cube = SteenrodCube(pd)
    f2 = khovanov_homology(pd)
    for key in cube.by_grading:
        assert len(cube.cocycle_basis(*key)) == f2.get(key, 0)


def test_sq1_is_a_link_invariant_across_diagrams():
    # The (3,4)-torus knot as the table diagram and as the closure of (sigma_1 sigma_2)^4: Sq^1 is an
    # invariant, so the two diagrams (and a reduction) agree.
    table = sq1_ranks(from_name("8_19").pd_code)
    braid = knots.from_braid((1, 2, 1, 2, 1, 2, 1, 2)).pd_code
    assert table == sq1_ranks(braid) == sq1_ranks(reduced(braid))
