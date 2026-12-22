# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from tetradrome import invariants, knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams import OrientedDiagram, codes
from tetradrome.diagrams.reduction import relabellings

NAMES = [row["name"] for row in ki.rows()[1:2977:40]]



@pytest.mark.parametrize("name", NAMES)
def test_a_diagram_comes_back_from_its_codes(name):
    knot = knots.from_name(name)
    code, signs = knots.gauss_code(knot)
    same = relabellings(knot.pd_code)[0]
    assert knots.from_gauss(code, signs=signs).pd_code == same
    first = signs[abs(code[0])] > 0
    assert knots.from_gauss(code, first_positive=first).pd_code == same
    assert knots.from_dt(knots.dt_code(knot), first_positive=first).pd_code == same


@pytest.mark.parametrize("name", NAMES)
def test_knotinfo_s_dt_code_is_the_knot_or_its_mirror(name):
    code = ast.literal_eval(ki.lookup(name)["dt_notation"])
    jones = [invariants.compute(knots.from_dt(code, first_positive=positive), "jones_polynomial",
                                validate="off").value for positive in (True, False)]
    known = ki.known_answer(name, "jones_polynomial")
    assert known in jones
    low, coefficients = known
    assert sorted(jones) == sorted([known, (-(low + len(coefficients) - 1), coefficients[::-1])])


def test_the_first_crossing_has_the_sign_asked_for():
    code, _ = knots.gauss_code(knots.from_name("7_5"))
    for positive in (True, False):
        diagram = OrientedDiagram.from_pd(codes.pd_from_gauss(code, first_positive=positive))
        assert {sign > 0 for sign in diagram.signs} == {positive}  # 7_5 is a positive or negative knot


@pytest.mark.parametrize("arguments,message", [
    ({}, "does not tell a knot from its mirror"),
    ({"signs": {1: 1, 2: 1, 3: 1}, "first_positive": True}, "and not both"),
    ({"signs": {1: 1, 2: 1}}, "signs must be 1 or -1"),
    ({"signs": {1: 1, 2: 1, 3: -1}}, "no plane diagram"),
])
def test_a_gauss_code_needs_its_mirror_image_settled(arguments, message):
    with pytest.raises(ValueError, match=message):
        knots.from_gauss([1, -2, 3, -1, 2, -3], **arguments)


def test_codes_no_plane_diagram_has():
    with pytest.raises(ValueError, match="no plane diagram"):
        knots.from_gauss([1, 2, -1, -2], first_positive=True)  # the virtual trefoil
    with pytest.raises(ValueError, match="once over and once under"):
        knots.from_gauss([1, -2, 1, 2], first_positive=True)
    with pytest.raises(ValueError, match="even numbers from 2 to 6"):
        knots.from_dt([4, 6, 3], first_positive=True)
    with pytest.raises(ValueError, match="empty"):
        knots.from_gauss([], first_positive=True)


def test_a_connected_sum_s_code_needs_signs():
    square = knots.connected_sum(knots.from_name("3_1"), knots.mirror(knots.from_name("3_1")))
    code, signs = knots.gauss_code(square)
    with pytest.raises(ValueError, match="connected sum"):
        knots.from_gauss(code, first_positive=True)
    assert knots.from_gauss(code, signs=signs).pd_code == square.pd_code
