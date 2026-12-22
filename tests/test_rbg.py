# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome.errors import TetradromeError
from tetradrome.fourmanifolds.rbg import RBGLink


def test_a_special_rbg_link():
    # R a 0-framed unknot; B and G are 0-framed meridians of R (linking 1), unlinked from each other.
    link = RBGLink(((0, 1, 1), (1, 0, 0), (1, 0, 0)))
    assert link.first_homology_is_Z()
    assert link.recovers_sphere((0, 2))   # R u G surgers to a homology sphere
    assert link.recovers_sphere((0, 1))   # R u B surgers to a homology sphere
    assert link.is_rbg_link()


def test_unlinked_components_are_not_an_rbg_link():
    link = RBGLink(((0, 0, 0), (0, 0, 0), (0, 0, 0)))
    assert not link.first_homology_is_Z()   # H_1 = Z^3, not Z
    assert not link.is_rbg_link()


def test_a_sublink_that_misses_a_homology_sphere():
    # R u B has a 2x2 linking matrix of determinant -4, not +-1.
    link = RBGLink(((0, 2, 1), (2, 0, 0), (1, 0, 0)))
    assert not link.recovers_sphere((0, 1))
    assert not link.is_rbg_link()


def test_wrong_shape_rejected():
    with pytest.raises(TetradromeError):
        RBGLink(((0, 1), (1, 0)))


def test_non_symmetric_rejected():
    with pytest.raises(TetradromeError):
        RBGLink(((0, 1, 1), (2, 0, 0), (1, 0, 0)))


from tetradrome.diagrams.build import from_name, from_pd
from tetradrome.fourmanifolds.rbg import surgered_knot_pd
from tetradrome.invariants import seifert
from tetradrome.invariants.jones import jones_by_scan
from tetradrome.diagrams.morse import morse_diagram
from tetradrome.diagrams.reduction import reduced

# Two special RBG links (Manolescu-Piccirillo style), each as a B-flat strand diagram: the cup,
# cap and crossing events below and above the band, the strands the band spans, and R's strand.
_EXAMPLE_A = dict(
    below=[("cup", 1, "G"), ("cup", 1, "G"), ("x", 0, -1), ("x", 2, -1), ("x", 2, -1), ("x", 2, -1)],
    above=[("x", 2, 1), ("x", 0, -1), ("x", 1, -1), ("cap", 2), ("cap", 1)],
    low=0, high=2, removed=1,
)
_EXAMPLE_B = dict(
    below=[("cup", 1, "G"), ("cup", 0, "G"), ("x", 2, -1), ("x", 1, -1), ("x", 1, -1), ("x", 3, 1)],
    above=[("x", 1, 1), ("x", 0, -1), ("x", 1, 1), ("x", 2, 1), ("cap", 2), ("cap", 0)],
    low=2, high=4, removed=4,
)


def _jones_up_to_mirror(pd):
    low, coeffs = jones_by_scan(morse_diagram(reduced(pd)))
    high = low + len(coeffs) - 1
    return min((low, coeffs), (-high, tuple(reversed(coeffs))))


def _k_g_is(example, r, name):
    pd = surgered_knot_pd(example["below"], example["above"], example["low"], example["high"],
                          example["removed"], r)
    reference = (0, (1,)) if name == "unknot" else _jones_up_to_mirror(from_name(name).pd_code)
    assert _jones_up_to_mirror(pd) == reference


def test_k_g_of_example_a_by_surgery_coefficient():
    _k_g_is(_EXAMPLE_A, -1, "unknot")
    _k_g_is(_EXAMPLE_A, 0, "6_2")
    _k_g_is(_EXAMPLE_A, 1, "8_6")
    _k_g_is(_EXAMPLE_A, 2, "10_20")


def test_k_g_of_example_b_by_surgery_coefficient():
    _k_g_is(_EXAMPLE_B, -1, "8_8")
    _k_g_is(_EXAMPLE_B, 0, "6_3")
    _k_g_is(_EXAMPLE_B, 1, "unknot")
    _k_g_is(_EXAMPLE_B, 2, "6_2")


# A special RBG link with both diagrams: B flat (gives K_G) and the same link redrawn with G flat
# (gives K_B), from Manolescu-Piccirillo style random search. The expected diagrams of K_G and K_B
# at each surgery coefficient r are given as PD codes, and surgered_knot_pd must reproduce them.
_PAIR_FLAT_B = dict(
    below=[("cup", 0, "G"), ("cup", 1, "G"), ("x", 0, -1)],
    above=[("x", 1, -1), ("x", 3, 1), ("x", 2, 1), ("x", 1, -1), ("x", 1, -1), ("x", 1, -1),
           ("x", 2, 1), ("x", 1, 1), ("cap", 0), ("cap", 1)],
    low=2, high=4, removed=4,
)
_PAIR_FLAT_G = dict(
    below=[("cup", 0, "G"), ("cup", 1, "G"), ("x", 0, 1)],
    above=[("x", 1, 1), ("x", 3, -1), ("x", 2, -1), ("x", 1, 1), ("x", 1, 1), ("x", 1, 1),
           ("x", 2, -1), ("x", 1, -1), ("cap", 0), ("cap", 1)],
    low=2, high=4, removed=4,
)
_EXPECTED_K_G = {
    -1: [[1,23,2,22],[4,20,5,19],[21,3,22,2],[28,15,29,16],[18,6,19,5],[7,27,8,26],[16,27,17,28],[13,6,14,7],[14,18,15,17],[20,12,21,11],[3,12,4,13],[8,29,9,0],[10,24,11,23],[24,10,25,9],[25,1,26,0]],
    0: [[2,16,3,15],[23,12,24,13],[13,5,14,4],[3,23,4,22],[14,21,15,22],[10,1,11,2],[11,17,12,16],[18,10,19,9],[25,8,0,9],[7,24,8,25],[6,20,7,19],[20,6,21,5],[17,1,18,0]],
    1: [[3,15,4,14],[4,11,5,12],[21,12,0,13],[13,20,14,21],[9,2,10,3],[10,16,11,15],[16,8,17,7],[1,8,2,9],[6,18,7,17],[18,6,19,5],[19,1,20,0]],
    2: [[4,11,5,12],[14,3,15,4],[21,12,0,13],[13,20,14,21],[9,2,10,3],[10,16,11,15],[16,8,17,7],[1,8,2,9],[6,18,7,17],[18,6,19,5],[19,1,20,0]],
}
_EXPECTED_K_B = {
    -1: [[1,15,2,14],[15,10,16,11],[16,0,17,21],[11,3,12,2],[20,3,21,4],[4,19,5,20],[5,13,6,12],[13,7,14,6],[18,7,19,8],[8,17,9,18],[9,0,10,1]],
    0: [[1,16,2,17],[4,20,5,19],[9,2,10,3],[20,13,21,14],[24,4,25,3],[14,6,15,5],[25,8,0,9],[10,23,11,24],[6,16,7,15],[18,8,19,7],[22,11,23,12],[12,21,13,22],[17,0,18,1]],
    1: [[1,24,2,25],[6,21,7,22],[23,4,24,5],[9,27,10,26],[16,7,17,8],[27,18,28,19],[29,9,0,8],[19,11,20,10],[5,12,6,13],[14,3,15,4],[11,21,12,20],[22,14,23,13],[2,15,3,16],[17,28,18,29],[25,0,26,1]],
    2: [[1,24,2,25],[8,17,9,18],[18,7,19,8],[5,20,6,21],[21,4,22,5],[6,30,7,29],[15,23,16,22],[14,3,15,4],[32,23,33,24],[33,3,34,2],[26,10,27,9],[35,10,0,11],[11,34,12,35],[12,28,13,27],[28,14,29,13],[31,16,32,17],[19,30,20,31],[25,0,26,1]],
}


def _fingerprint(pd):
    """Determinant, |signature| and canonical Alexander polynomial: a mirror-blind knot fingerprint."""
    matrix = seifert.seifert_matrix_from_pd(reduced(pd))
    return (seifert.determinant(matrix), abs(seifert.signature(matrix)),
            seifert.canonical_alexander(seifert.alexander_polynomial(matrix)))


def test_k_g_from_the_b_flat_diagram_matches_the_expected_knots():
    for r, expected in _EXPECTED_K_G.items():
        pd = surgered_knot_pd(_PAIR_FLAT_B["below"], _PAIR_FLAT_B["above"], _PAIR_FLAT_B["low"],
                              _PAIR_FLAT_B["high"], _PAIR_FLAT_B["removed"], r)
        assert _fingerprint(pd) == _fingerprint(from_pd(expected).pd_code)


def test_k_b_is_the_same_function_on_the_g_flat_diagram():
    for r, expected in _EXPECTED_K_B.items():
        pd = surgered_knot_pd(_PAIR_FLAT_G["below"], _PAIR_FLAT_G["above"], _PAIR_FLAT_G["low"],
                              _PAIR_FLAT_G["high"], _PAIR_FLAT_G["removed"], r)
        assert _fingerprint(pd) == _fingerprint(from_pd(expected).pd_code)


# A special RBG link (found by random search) whose K_G is the Conway knot 11n_34: B flat, l = 0,
# r = -1. Surgering R by -1 and B by 0 carries G to the Conway knot. Jones places K_G in the
# Conway/Kinoshita-Terasaka mutant class (the two share every polynomial); the Seifert genus, 3 for
# the Conway knot and 2 for Kinoshita-Terasaka, tells them apart and is a knot Floer computation,
# not a diagram property, so it is checked on the engine rather than here. K_B, the trace sibling
# with the Conway knot's 0-surgery, needs the dual surgery and is not built here.
_CONWAY_RBG = dict(
    below=[("cup", 1, "G"), ("cup", 0, "G"), ("x", 3, -1), ("x", 2, 1), ("x", 0, 1),
           ("x", 1, -1), ("x", 1, -1)],
    above=[("x", 1, 1), ("x", 3, -1), ("x", 2, 1), ("x", 0, -1), ("x", 3, -1), ("x", 2, 1),
           ("x", 1, 1), ("x", 1, 1), ("cap", 0), ("cap", 1)],
    low=2, high=4, removed=3,
)


def test_k_g_of_the_conway_rbg_link_is_in_the_conway_mutant_class():
    pd = surgered_knot_pd(_CONWAY_RBG["below"], _CONWAY_RBG["above"], _CONWAY_RBG["low"],
                          _CONWAY_RBG["high"], _CONWAY_RBG["removed"], -1)
    assert _jones_up_to_mirror(pd) == _jones_up_to_mirror(from_name("11n_34").pd_code)


from tetradrome.diagrams import links as _links
from tetradrome.fourmanifolds.rbg import rbg_link_pd


def _absolute_linkings(pd):
    matrix = _links.linking_matrix(pd)
    return len(matrix), sorted(abs(matrix[i][j]) for i in range(len(matrix))
                               for j in range(i + 1, len(matrix)))


def test_rbg_link_has_the_special_linking_signature():
    # A special RBG link: three components, B and G each link R once, B and G are unlinked.
    for example in (_EXAMPLE_A, _EXAMPLE_B):
        components, linkings = _absolute_linkings(
            rbg_link_pd(example["below"], example["above"], example["low"], example["high"]))
        assert components == 3
        assert linkings == [0, 1, 1]
