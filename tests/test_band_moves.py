# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.diagrams.build import from_name
from tetradrome.diagrams.reduction import reduced
from tetradrome.diagrams.links import component_count
from tetradrome.fourmanifolds.band_moves import (
    _face_count,
    _is_two_component_unlink,
    is_planar,
    oriented_band,
    single_band_slice_certificate,
)


def test_the_face_count_and_planarity_match_eulers_formula_on_knots():
    # A connected plane knot diagram with c crossings has c + 2 faces (V - E + F = 2).
    trefoil = reduced(from_name("3_1").pd_code)
    assert _face_count(trefoil) == len(trefoil) + 2 == 5
    assert is_planar(trefoil)
    figure_eight = reduced(from_name("4_1").pd_code)
    assert _face_count(figure_eight) == len(figure_eight) + 2 == 6
    assert is_planar(figure_eight)


def test_an_oriented_band_on_a_knot_is_a_planar_saddle():
    # A band in a face splits the one-component knot into a two-component link without a new crossing.
    trefoil = reduced(from_name("3_1").pd_code)
    arcs = sorted({arc for crossing in trefoil for arc in crossing})
    saddles = [oriented_band(trefoil, a, b)
               for i, a in enumerate(arcs) for b in arcs[i + 1:]]
    saddles = [result for result in saddles if result is not None]
    assert saddles, "a trefoil face admits an oriented band"
    for result in saddles:
        assert is_planar(result)
        assert len(result) == len(trefoil)            # a band adds no crossing
        assert component_count(result) == 2           # an oriented saddle on a knot splits it


def test_the_unlink_detector_tells_the_two_unlink_from_the_hopf_link():
    # The soundness kernel: Khovanov rank is 4 for both, so the detector checks the split structure.
    assert _is_two_component_unlink((), "off")                       # no crossings: split unlink
    assert _is_two_component_unlink(((1, 2, 2, 1), (3, 4, 4, 3)), "off")  # two split kinked unknots
    hopf = knots.link_from_braid([1, 1]).pd_code
    assert component_count(hopf) == 2
    assert not _is_two_component_unlink(hopf, "off")                 # the Hopf link is not the unlink


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2", "6_2", "7_1"])
def test_a_single_band_certificate_is_never_given_to_a_non_slice_knot(name):
    # None of these is slice (nonzero signature or s), so no oriented band can give the unlink: the
    # certificate must stay one-sided and refuse to certify them.
    assert single_band_slice_certificate(from_name(name)).certified is False
