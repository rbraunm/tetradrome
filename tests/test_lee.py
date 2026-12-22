# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest

from tetradrome import knots
from tetradrome.engines import khovanov

KNOTS = ["3_1", "4_1", "5_1", "5_2", "6_1", "6_2", "6_3", "7_4"]


@pytest.mark.parametrize("name", KNOTS)
def test_lee_homology_is_two_dimensional(name):
    pd = knots.from_name(name).pd_code
    assert khovanov.lee_homology(pd) == {0: 2}


@pytest.mark.parametrize("name", KNOTS)
def test_lee_complex_d_squared_holds(name):
    pd = knots.from_name(name).pd_code
    khovanov.lee_complex(pd).verify_d_squared()


@pytest.mark.parametrize("name", KNOTS)
def test_lee_complex_has_same_generators_as_khovanov(name):
    pd = knots.from_name(name).pd_code
    assert khovanov.lee_complex(pd).total_dim() == khovanov.unreduced_size(pd)


def test_unknot_lee_homology():
    assert khovanov.lee_homology(()) == {0: 2}


def test_empty_diagram_rejected_in_cube():
    with pytest.raises(ValueError, match=r"empty diagram"):
        khovanov.lee_complex(())
