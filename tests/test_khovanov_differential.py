# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest

from tetradrome import knots
from tetradrome.engines import khovanov

# Enhanced states are exponential in the crossings.
KNOTS = ["3_1", "4_1", "5_1", "5_2", "6_1"]


@pytest.mark.parametrize("name", KNOTS)
def test_d_squared_is_zero(name):
    pd = knots.from_name(name).pd_code
    complexes = khovanov.khovanov_complexes(pd)
    assert complexes
    for cx in complexes.values():
        cx.verify_d_squared()


@pytest.mark.parametrize("name", KNOTS)
def test_complexes_account_for_every_generator(name):
    pd = knots.from_name(name).pd_code
    complexes = khovanov.khovanov_complexes(pd)
    total = sum(cx.total_dim() for cx in complexes.values())
    assert total == khovanov.unreduced_size(pd)


def test_per_grading_dimensions_match_chain_dimensions():
    pd = knots.from_name("5_2").pd_code
    expected = khovanov.chain_dimensions(pd)
    got: dict[tuple[int, int], int] = {}
    for j, cx in khovanov.khovanov_complexes(pd).items():
        for i in cx.degrees():
            got[(i, j)] = cx.dim(i)
    assert got == expected


def test_empty_diagram_rejected():
    with pytest.raises(ValueError, match=r"empty diagram"):
        khovanov.khovanov_complexes(())
