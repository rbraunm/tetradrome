# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome.errors import TetradromeError
from tetradrome.fourmanifolds.forms import E8, IntegralForm, standard


def test_e8_is_even_unimodular_positive_definite():
    form = IntegralForm(E8)
    assert (form.rank, form.determinant, form.signature) == (8, 1, 8)
    assert form.is_even and form.is_unimodular and form.is_positive_definite


def test_the_standard_form():
    form = standard(5)
    assert form.signature == 5 and form.determinant == 1 and not form.is_even
    assert form.embedding(5) is not None
    assert (-form).signature == -5


def test_the_orthogonal_sum_adds_signature_and_multiplies_determinant():
    one, other = IntegralForm([[2, 1], [1, 2]]), IntegralForm([[3]])
    summed = one + other
    assert summed.rank == 3
    assert summed.signature == one.signature + other.signature
    assert summed.determinant == one.determinant * other.determinant


def test_the_discriminant_group():
    assert IntegralForm([[2, 0], [0, 4]]).discriminant_group() == (2, 4)
    assert IntegralForm([[2, 1], [1, 2]]).discriminant_group() == (3,)
    assert IntegralForm([[1]]).discriminant_group() == ()


def test_which_forms_embed_in_the_standard_one():
    # E8 is even, so it is not Z^8 and embeds in no Z^8.
    assert IntegralForm(E8).embedding(8) is None
    # D4 embeds in Z^4 but not Z^3.
    d4 = IntegralForm([[2, -1, -1, -1], [-1, 2, 0, 0], [-1, 0, 2, 0], [-1, 0, 0, 2]])
    assert d4.embedding(4) is not None
    assert d4.embedding(3) is None


def test_the_nearest_lattice_point():
    form = standard(3)
    assert form.nearest([0, 0, 0]) == 0
    from fractions import Fraction

    assert form.nearest([Fraction(1, 2)] * 3) == Fraction(3, 4)


def test_an_embedding_realises_the_products():
    form = IntegralForm([[2, -1], [-1, 2]])
    vectors = form.embedding(3)
    assert [[sum(a * b for a, b in zip(u, v)) for v in vectors] for u in vectors] == form.matrix


def test_a_non_positive_form_has_no_embedding():
    with pytest.raises(TetradromeError, match="positive definite"):
        IntegralForm([[-1]]).embedding(1)
