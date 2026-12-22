# SPDX-License-Identifier: Apache-2.0

"""The engines agree on which mirror image a diagram draws."""
import pytest

from tetradrome import knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams import seifert_structure
from tetradrome.diagrams.braid_closure import pd_from_braid
from tetradrome.diagrams.morse import morse_diagram
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines import bordered
from tetradrome.engines.khovanov import rasmussen_s
from tetradrome.invariants import jones, seifert

ALTERNATING = ["3_1", "5_1", "5_2", "6_2", "7_3", "7_4", "7_5"]


def _mirror(pd):
    """Every crossing changed, relabelled so that each list starts at the incoming understrand."""
    last = 2 * len(pd)
    return tuple((b, c, d, a) if d == b % last + 1 else (d, a, b, c)
                 for a, b, c, d in pd)


@pytest.mark.parametrize("name", ALTERNATING)
def test_s_tau_and_signature_agree_on_alternating_knots(name):
    """s = 2 tau = -signature for an alternating knot, whichever engine computes each."""
    pd = knots.from_name(name).pd_code
    signature = seifert.signature(seifert.seifert_matrix_from_braid(ki.braid_word(name)))
    assert signature != 0
    assert rasmussen_s(pd) == 2 * bordered.complex_invariants(
        morse_diagram(reduced(pd)))["tau"] == -signature


@pytest.mark.parametrize("word", [[1, 1, 1], [1, 1, 1, 1, 1], [1, 2, 1, 2, 1, 2, 1, 2]])
def test_a_positive_braid_has_positive_crossings_and_s_twice_the_genus(word):
    pd = pd_from_braid(word)
    structure = seifert_structure(pd)
    assert set(structure.crossing_signs) == {1}
    strands = max(word) + 1
    assert rasmussen_s(pd) == len(word) - strands + 1 == 2 * structure.genus


@pytest.mark.parametrize("name", ["3_1", "5_2", "6_2"])
def test_the_mirror_diagram_gives_the_mirror_values(name):
    pd = knots.from_name(name).pd_code
    assert rasmussen_s(_mirror(pd)) == -rasmussen_s(pd) != 0
    low, coefficients = jones.jones_polynomial(pd)
    assert jones.jones_polynomial(_mirror(pd)) == (
        -(low + len(coefficients) - 1), tuple(reversed(coefficients)))
