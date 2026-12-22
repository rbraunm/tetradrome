# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import invariants, knots
from tetradrome.algebra.factoring import times
from tetradrome.diagrams import OrientedDiagram
from tetradrome.invariants.seifert import canonical_alexander


def _value(knot, invariant):
    return invariants.compute(knot, invariant, validate="off").value


def _spread(alexander, step):
    out = [0] * ((len(alexander) - 1) * step + 1)
    out[::step] = alexander
    return out


@pytest.mark.parametrize("name", ["3_1", "5_2", "7_6", "8_19", "9_42"])
def test_the_mirror(name):
    knot = knots.from_name(name)
    turned = knots.mirror(knot)
    assert knots.mirror(turned).pd_code == knot.pd_code
    assert OrientedDiagram.from_pd(turned.pd_code).signs == tuple(
        -sign for sign in OrientedDiagram.from_pd(knot.pd_code).signs)
    assert _value(turned, "homfly_polynomial") == {
        (-v, z): c for (v, z), c in _value(knot, "homfly_polynomial").items()}
    assert turned.shown_as == f"mirror of {name}"


@pytest.mark.parametrize("first,second", [("3_1", "4_1"), ("3_1", "3_1"), ("8_19", "5_2")])
def test_a_connected_sum(first, second):
    one, other = knots.from_name(first), knots.from_name(second)
    summed = knots.connected_sum(one, other)
    assert summed.crossing_number == one.crossing_number + other.crossing_number
    product: dict = {}
    for (v, z), c in _value(one, "homfly_polynomial").items():
        for (w, y), d in _value(other, "homfly_polynomial").items():
            product[v + w, z + y] = product.get((v + w, z + y), 0) + c * d
    assert _value(summed, "homfly_polynomial") == {k: c for k, c in product.items() if c}
    assert _value(summed, "signature") == _value(one, "signature") + _value(other, "signature")


def test_the_unknot_is_the_sum_s_identity():
    unknot = knots.mirror(knots.NormalizedDiagram(pd_code=(), source_notation="pd"))
    assert unknot.pd_code == ()
    knot = knots.from_name("4_1")
    assert knots.connected_sum(unknot, knot).pd_code == knot.pd_code


@pytest.mark.parametrize("name", ["3_1", "4_1"])
@pytest.mark.parametrize("strands,twists", [(2, 1), (2, -3), (2, 5), (3, 1), (3, -2)])
def test_a_cable_s_alexander_polynomial(name, strands, twists):
    """Delta of the cable is that of T(p, q) times Delta(t^p) (Seifert)."""
    knot = knots.from_name(name)
    cabled = knots.cable(knot, strands, twists)
    torus = (1,) if abs(twists) == 1 else _value(
        knots.from_braid(list(range(1, strands)) * abs(twists)), "alexander_polynomial")
    assert _value(cabled, "alexander_polynomial") == canonical_alexander(
        times(list(torus), _spread(_value(knot, "alexander_polynomial"), strands)))


@pytest.mark.parametrize("twists,tau", [(-1, 1), (0, 1), (1, 1), (2, 0), (3, 0)])
def test_positive_doubles_of_the_trefoil(twists, tau):
    """tau(D+(K, t)) is 1 for t < 2 tau(K) and 0 from there on (Hedden)."""
    double = knots.whitehead_double(knots.from_name("3_1"), twists)
    assert _value(double, "ozsvath_szabo_tau") == tau
    assert _value(double, "alexander_polynomial") == canonical_alexander(
        [-twists, 2 * twists + 1, -twists])
    assert _value(double, "three_genus") == 1


def test_s_is_not_twice_tau():
    """The 2-twisted positive double of the trefoil (Hedden-Ording)."""
    double = knots.whitehead_double(knots.from_name("3_1"), 2)
    assert (_value(double, "rasmussen_s"), _value(double, "ozsvath_szabo_tau")) == (2, 0)


def test_the_negative_clasp_mirrors_the_positive_one():
    knot = knots.from_name("3_1")
    negative = knots.whitehead_double(knot, 1, positive_clasp=False)
    positive = knots.whitehead_double(knots.mirror(knot), -1)
    assert _value(negative, "homfly_polynomial") == {
        (-v, z): c for (v, z), c in _value(positive, "homfly_polynomial").items()}


def test_what_is_refused():
    knot = knots.from_name("3_1")
    unknot = knots.NormalizedDiagram(pd_code=(), source_notation="pd")
    with pytest.raises(ValueError, match="is not a knot on two or more strands"):
        knots.cable(knot, 2, 4)
    with pytest.raises(ValueError, match="torus knot"):
        knots.cable(unknot, 2, 3)
    with pytest.raises(ValueError, match="twist knot"):
        knots.whitehead_double(unknot, 1)
