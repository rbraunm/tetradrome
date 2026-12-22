# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.algebra import integer_matrices
from tetradrome.errors import TetradromeError
from tetradrome.fourmanifolds.kirby import FramedLink


def _congruent(a, b):
    """Two forms share signature and determinant, so they are congruent over Q here."""
    fa, fb = a.intersection_form, b.intersection_form
    return (fa.signature, abs(fa.determinant)) == (fb.signature, abs(fb.determinant))


def test_a_handle_slide_is_a_change_of_basis_of_the_intersection_form():
    link = FramedLink(((2, 1, 0), (1, 3, -1), (0, -1, 4)))
    form = [list(row) for row in link.linking]
    for mover, over in ((0, 1), (2, 0), (1, 2)):
        elementary = integer_matrices.identity(3)
        elementary[mover][over] = 1
        expected = integer_matrices.product(
            integer_matrices.product(elementary, form), integer_matrices.transpose(elementary))
        slid = [list(row) for row in link.handle_slide(mover, over).linking]
        assert slid == expected
        assert _congruent(link, link.handle_slide(mover, over))


def test_a_blow_up_adds_an_orthogonal_plus_or_minus_one():
    link = FramedLink(((2, 1), (1, 3)))
    up = link.blow_up(1)
    assert up.components == 3
    assert up.intersection_form.signature == link.intersection_form.signature + 1
    assert abs(up.intersection_form.determinant) == abs(link.intersection_form.determinant)
    down = link.blow_up(-1)
    assert down.intersection_form.signature == link.intersection_form.signature - 1


def test_blow_up_then_blow_down_returns_the_link():
    link = FramedLink(((2, 1), (1, 3)))
    assert link.blow_up(1).blow_down(2).linking == link.linking
    assert link.blow_up(-1).blow_down(2).linking == link.linking


def test_blowing_down_a_linked_component_applies_the_kirby_correction():
    # A +1-framed unknot linked once with each of two others; blowing it down lowers b2 and
    # signature by one and subtracts v v^T from the rest.
    link = FramedLink(((1, 1, 1), (1, 3, 0), (1, 0, 2)))
    down = link.blow_down(0)
    assert down.components == 2
    assert down.intersection_form.signature == link.intersection_form.signature - 1
    assert [list(row) for row in down.linking] == [[2, -1], [-1, 1]]


def test_from_a_framed_link_diagram():
    # The Hopf link with framings 0 and 0: linking number +-1 off the diagonal.
    hopf = knots.link_from_braid([1, 1])
    framed = FramedLink.from_diagram(hopf, (0, 0))
    assert framed.components == 2
    assert framed.linking[0][0] == 0 and framed.linking[1][1] == 0
    assert abs(framed.linking[0][1]) == 1
    assert abs(framed.intersection_form.determinant) == 1  # det of [[0,1],[1,0]]


def test_what_is_refused():
    link = FramedLink(((2, 1), (1, 3)))
    with pytest.raises(TetradromeError, match="over itself"):
        link.handle_slide(1, 1)
    with pytest.raises(TetradromeError, match="only a .*framed component"):
        link.blow_down(0)  # framing 2, not +-1
    with pytest.raises(TetradromeError, match="not symmetric"):
        FramedLink(((1, 2), (3, 1)))
    with pytest.raises(TetradromeError, match="need"):
        FramedLink.from_diagram(knots.from_name("3_1"), (0, 0))
