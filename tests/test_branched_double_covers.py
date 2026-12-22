# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

from tetradrome import knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.reduction import reduced
from tetradrome.fourmanifolds.branched_double_covers import (
    d_invariants,
    goeritz_forms,
    is_alternating,
)

ALTERNATING = [row["name"] for row in ki.rows()
               if row["alternating"] == "Y" and row["category"] in ("3", "4", "5", "6", "7", "8")]


def _pd(name):
    return reduced(knots.from_name(name).pd_code)


@pytest.mark.parametrize("name", ALTERNATING)
def test_the_goeritz_forms_have_the_determinant_and_signature(name):
    own, mirror = goeritz_forms(_pd(name))
    determinant, signature = (int(ki.lookup(name)[column]) for column in ("determinant", "signature"))
    assert own.is_positive_definite and mirror.is_positive_definite
    assert own.determinant == mirror.determinant == determinant
    # The branched cover is -(own) and +(mirror)'s boundary; its d at the spin structure is -sig/4.
    name_pd = _pd(name)
    assert 4 * d_invariants(name_pd).at_spin_structure == -signature
    assert own.rank + mirror.rank == len(_oriented(name_pd).faces) - 2


def _oriented(pd):
    from tetradrome.diagrams.oriented import OrientedDiagram

    return OrientedDiagram.from_pd(pd)


def test_either_form_gives_the_same_d_invariants():
    pd = _pd("7_4")
    # The two Goeritz forms number H_1 differently, so the d-invariants match as a multiset.
    assert sorted(d_invariants(pd, by_mirror=False).values.values()) == sorted(
        d_invariants(pd, by_mirror=True).values.values())


def test_the_trefoil_s_double_cover_is_a_lens_space():
    # Sigma(3_1) = L(3, 1); its d-invariants are 1/2, -1/6, -1/6 (Ozsvath-Szabo).
    values = sorted(d_invariants(_pd("3_1")).values.values())
    assert values == [Fraction(-1, 6), Fraction(-1, 6), Fraction(1, 2)]


def test_the_mirror_negates_the_d_invariants():
    knot = _pd("5_2")
    mirror = reduced(knots.mirror(knots.from_name("5_2")).pd_code)
    assert sorted(d_invariants(mirror).values.values()) == sorted(
        -d for d in d_invariants(knot).values.values())


def test_a_slice_alternating_knot_has_a_vanishing_metabolizer():
    assert d_invariants(_pd("6_1")).vanishing_metabolizer() is not None
    # 8_8 is slice; 9_2 is not, and its determinant is 15, not a square, so there is no metabolizer.
    assert d_invariants(_pd("8_8")).vanishing_metabolizer() is not None


def test_an_algebraically_slice_but_not_slice_knot_fails_the_obstructions():
    pd = _pd("12a_169")
    assert d_invariants(pd).vanishing_metabolizer() is None
    assert [form.embedding(form.rank) is not None for form in goeritz_forms(pd)] == [False, True]


def test_a_nonalternating_knot_is_refused():
    assert not is_alternating(_pd("8_19"))
    with pytest.raises(ValueError, match="not alternating"):
        goeritz_forms(_pd("8_19"))


from tetradrome.fourmanifolds.branched_double_covers import first_homology, linking_form


@pytest.mark.parametrize("name,determinant", [("3_1", 3), ("4_1", 5), ("5_1", 5), ("6_2", 11),
                                              ("7_4", 15)])
def test_first_homology_of_the_double_cover_has_order_the_determinant(name, determinant):
    homology = first_homology(reduced(knots.from_name(name).pd_code))
    order = 1
    for summand in homology:
        order *= summand
    assert order == determinant


def test_the_double_cover_linking_form_is_symmetric_on_every_class():
    pd = reduced(knots.from_name("6_2").pd_code)
    form = linking_form(pd)
    classes = first_homology(pd)
    size = classes[0]  # H_1 = Z/11, so 11 classes
    assert len(form) == size * size
    assert all(form[(i, j)] == form[(j, i)] for i in range(size) for j in range(size))
