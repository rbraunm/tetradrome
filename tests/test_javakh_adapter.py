# SPDX-License-Identifier: Apache-2.0

import shutil

import pytest

from tetradrome import invariants, knots
from tetradrome.backends import khovanov_groups
from tetradrome.backends.javakh_adapter import JavaKhValidator, parse_groups

needs_javakh = pytest.mark.skipif(shutil.which("javakh") is None, reason="javakh not on PATH")
TREFOIL_Z = '"q^1*t^0*Z[0] + q^3*t^0*Z[0] + q^5*t^2*Z[0] + q^7*t^3*Z[2] + q^9*t^3*Z[0]"\n'


def test_integral_output():
    groups = parse_groups(TREFOIL_Z)
    assert groups == {(0, 1): (1, ()), (0, 3): (1, ()), (2, 5): (1, ()), (3, 7): (0, (2,)),
                      (3, 9): (1, ())}
    assert khovanov_groups.over_f2(groups) == {
        (0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 7): 1, (2, 7): 1, (3, 9): 1}
    assert khovanov_groups.width(groups) == 2


def test_orders_become_prime_powers():
    assert parse_groups('"2*q^-3*t^-1*Z[0,12] + q^1*t^0*Z[8]"') == {
        (-1, -3): (2, (3, 3, 4, 4)), (0, 1): (0, (8,))}


def test_rational_output():
    assert khovanov_groups.over_q(parse_groups('"q^1*t^0 + 3*q^-5*t^2 "')) == {
        (0, 1): 1, (2, -5): 3}


def test_output_it_cannot_read_raises():
    for text in ("", '"q^1 + banana"'):
        with pytest.raises(ValueError, match="unparseable javakh term"):
            parse_groups(text)


@needs_javakh
@pytest.mark.parametrize("name", ["3_1", "4_1", "8_19", "9_42", "10_124"])
def test_javakh_agrees_with_every_invariant_it_covers(name):
    knot = knots.from_name(name)
    for invariant in JavaKhValidator.covered_invariants:
        native = invariants.compute(knot, invariant, validate="off").value
        assert JavaKhValidator().known_value(knot, invariant) == native


@needs_javakh
def test_its_version_is_the_built_commit():
    assert JavaKhValidator().version_info()["javakh"].startswith("git:")
