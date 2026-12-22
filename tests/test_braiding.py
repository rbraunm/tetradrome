# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.braid_closure import pd_from_braid
from tetradrome.diagrams import OrientedDiagram
from tetradrome.diagrams.braiding import braid_from_pd
from tetradrome.diagrams.reduction import reduced
from tetradrome.invariants.jones import jones_polynomial

SMALL = [row["name"] for row in ki.rows() if row["category"] in ("3", "4", "5", "6", "7")]


@pytest.mark.parametrize("name", SMALL + ["8_19", "8_20", "9_42"])
def test_the_braid_closes_to_the_knot(name):
    pd = knots.from_name(name).pd_code
    word = braid_from_pd(pd)
    if len(word) <= 13:
        assert jones_polynomial(pd_from_braid(word)) == jones_polynomial(pd)
    writhe = sum(1 if generator > 0 else -1 for generator in word)
    assert writhe == OrientedDiagram.from_pd(reduced(pd)).writhe


@pytest.mark.parametrize("name", ["6_1", "8_1", "9_35", "10_123"])
def test_every_circle_is_crossed_and_the_word_uses_every_strand(name):
    word = braid_from_pd(knots.from_name(name).pd_code)
    strands = max(map(abs, word)) + 1
    assert set(map(abs, word)) == set(range(1, strands))


def test_a_braid_closure_needs_no_moves():
    word = [1, 1, 1, 2, -1, 2]
    again = braid_from_pd(pd_from_braid(word))
    assert len(again) == len(word)
    assert sorted(map(abs, again)) in (sorted(map(abs, word)), sorted(3 - abs(g) for g in word))


def test_the_unknot_is_the_empty_word():
    assert braid_from_pd(pd_from_braid([1])) == ()
    assert braid_from_pd(pd_from_braid([1, 2, -3])) == ()
