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


def _a(n):
    return [[2 if i == j else -1 if abs(i - j) == 1 else 0 for j in range(n)] for i in range(n)]


def test_isometry_of_definite_forms():
    assert IntegralForm(E8).is_isometric_to(IntegralForm(E8))
    # Both are unimodular of signature 8, but E8 is even and Z^8 is odd, so not isometric.
    assert not IntegralForm(E8).is_isometric_to(standard(8))
    # The unique odd unimodular rank-2 form: [[2,1],[1,1]] is a change of basis of the identity.
    assert IntegralForm([[1, 0], [0, 1]]).is_isometric_to(IntegralForm([[2, 1], [1, 1]]))
    assert IntegralForm([[1, 0], [0, 4]]).is_isometric_to(IntegralForm([[4, 0], [0, 1]]))


def test_a_permuted_basis_is_isometric():
    a3 = IntegralForm(_a(3))
    permuted = IntegralForm([[_a(3)[p][q] for q in (2, 0, 1)] for p in (2, 0, 1)])
    assert a3.is_isometric_to(permuted)
    assert not a3.is_isometric_to(standard(3))


def test_forms_with_the_same_determinant_but_different_discriminant_groups_are_not_isometric():
    # Z/4 against (Z/2)^2: same order 4, different group, so not isometric.
    assert IntegralForm([[4]]).rank == 1
    diagonal4 = IntegralForm([[2, 0], [0, 2]])
    assert diagonal4.discriminant_group() == (2, 2)
    # A cyclic-cokernel rank-2 form of determinant 4.
    cyclic = IntegralForm([[1, 0], [0, 4]])
    assert cyclic.discriminant_group() == (4,)
    assert not diagonal4.is_isometric_to(cyclic)


def test_the_number_of_shortest_vectors():
    # E8 has 240 roots (norm 2); the checkerboard D4 has 24.
    assert len(IntegralForm(E8)._vectors_by_norm[2]) == 240
    d4 = IntegralForm([[2, -1, -1, -1], [-1, 2, 0, 0], [-1, 0, 2, 0], [-1, 0, 0, 2]])
    assert len(d4._vectors_by_norm[2]) == 24


def test_the_discriminant_form_of_the_trefoil_lattice():
    # <3> has discriminant form on Z/3 with values 0, 1/3, 1/3 (k^2 / 3 mod 1).
    from fractions import Fraction

    form = IntegralForm([[3]]).discriminant_form()
    assert sorted(form[(i, i)] for i in range(3)) == [Fraction(0), Fraction(1, 3), Fraction(1, 3)]


from tetradrome.fourmanifolds.forms import donaldson_obstruction, rokhlin_obstruction


def test_definiteness_predicates():
    assert standard(4).is_positive_definite and standard(4).is_definite
    assert (-standard(4)).is_negative_definite and (-standard(4)).is_definite
    assert not IntegralForm([[0, 1], [1, 0]]).is_definite  # a hyperbolic form


def test_the_standard_form_is_diagonalizable_but_e8_is_not():
    assert standard(5).is_diagonalizable_over_Z
    assert (-standard(5)).is_diagonalizable_over_Z
    assert not IntegralForm(E8).is_diagonalizable_over_Z  # even, so not <+-1>^8


def test_diagonalizability_is_read_only_for_unimodular_definite_forms():
    with pytest.raises(TetradromeError):
        IntegralForm([[0, 1], [1, 0]]).is_diagonalizable_over_Z   # indefinite
    with pytest.raises(TetradromeError):
        IntegralForm([[2, 0], [0, 2]]).is_diagonalizable_over_Z   # not unimodular


def test_donaldson_forbids_the_non_standard_definite_form_e8():
    assert donaldson_obstruction(IntegralForm(E8)).forbids          # definite, unimodular, not diagonal
    assert not donaldson_obstruction(standard(8)).forbids           # the standard form is realized
    assert not donaldson_obstruction(IntegralForm([[0, 1], [1, 0]])).forbids  # indefinite: no claim


def test_rokhlin_forbids_e8_but_not_its_double():
    assert rokhlin_obstruction(IntegralForm(E8)).forbids            # signature 8, not a multiple of 16
    assert not rokhlin_obstruction(IntegralForm(E8) + IntegralForm(E8)).forbids  # signature 16
    assert not rokhlin_obstruction(standard(8)).forbids             # odd form: Rokhlin says nothing
