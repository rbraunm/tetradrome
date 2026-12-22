# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.leveling import slots
from tetradrome.diagrams.morse import morse_diagram, pd_from_morse
from tetradrome.diagrams.reduction import reduced
from tetradrome.diagrams.sweeping import _BEAM, _levels, _swept, narrow_sweep

SAMPLE = ["3_1", "4_1", "6_2", "8_19", "9_35", "10_123", "11a_35", "12a_40", "13n_388"]


def _diagram(name):
    return reduced(knots.from_name(name).pd_code)


def _cost(morse):
    # The levels between pieces, without the empty one below and above.
    return sum(2 ** width for width in morse.widths()[1:-1])


@pytest.mark.parametrize("name", SAMPLE)
def test_every_crossing_is_met_once_and_the_knot_is_drawn(name):
    diagram = _diagram(name)
    first, steps = narrow_sweep(diagram)
    assert sorted([first] + [step[0] for step in steps]) == list(range(len(diagram)))
    assert steps[-1][3] == 4
    assert pd_from_morse(morse_diagram(diagram)) == diagram


@pytest.mark.parametrize("name", SAMPLE)
def test_the_cost_compared_is_the_presentation_s(name):
    diagram = _diagram(name)
    across = {}
    for one, other in slots(diagram).values():
        across[one], across[other] = other, one
    costs = [found[0] for start in range(len(diagram))
             if (found := _swept(diagram, across, start, None)) is not None]
    assert _cost(morse_diagram(diagram)) == min(costs) - 1  # the closed top level counts 2^0


def test_the_levels_of_each_kind_of_crossing():
    assert [_levels(6, below) for below in (1, 2, 3, 4)] == [512, 64, 80, 84]
    assert _BEAM > 1


def test_wide_diagrams_are_swept_narrowly():
    # Swept from its first crossing, 12a_40 is 14 strands wide.
    assert max(morse_diagram(_diagram("12a_40")).widths()) <= 6
    twelve = [row["name"] for row in ki.rows() if row["category"] == "12"][::90]
    assert max(max(morse_diagram(_diagram(name)).widths()) for name in twelve) <= 8
