# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import catalog, knots
from tetradrome.errors import TetradromeError
from tetradrome.fourmanifolds.traces import KnotTrace, share_a_trace, trace_invariants


def test_the_intersection_form_and_boundary():
    trace = KnotTrace(knots.from_name("3_1"), -1)
    form = trace.intersection_form
    assert form.matrix == [[-1]] and form.signature == -1 and form.is_unimodular
    assert trace.boundary == "-1-surgery on 3_1"
    assert "framing -1" in trace.handles


def test_trace_invariants_include_tau_only_at_framing_zero():
    knot = knots.from_name("8_19")
    assert set(trace_invariants(KnotTrace(knot, 0), validate="off")) == {"nu", "abs_epsilon", "tau"}
    assert set(trace_invariants(KnotTrace(knot, 3), validate="off")) == {"nu", "abs_epsilon"}


@pytest.mark.heavy
def test_the_conway_knot_and_its_sibling_can_share_a_zero_trace():
    """Piccirillo's K' shares the 0-trace with the Conway knot; nu, |epsilon| and tau all vanish."""
    # The sibling's complex is costly, so read its trace invariants once.
    sibling = trace_invariants(KnotTrace(catalog.get("piccirillo_conway_sibling"), 0), validate="off")
    assert sibling == {"nu": 0, "abs_epsilon": 0, "tau": 0}
    assert trace_invariants(KnotTrace(knots.from_name("11n_34"), 0), validate="off") == sibling


def test_knots_with_different_nu_cannot_share_a_trace():
    with pytest.raises(TetradromeError, match="cannot share a 0-trace"):
        share_a_trace(KnotTrace(knots.from_name("3_1"), 0),
                      KnotTrace(knots.from_name("4_1"), 0), validate="off")


def test_traces_of_different_framings_are_not_comparable():
    knot = knots.from_name("3_1")
    with pytest.raises(TetradromeError, match="different framings"):
        share_a_trace(KnotTrace(knot, 0), KnotTrace(knot, 1), validate="off")


from tetradrome.fourmanifolds.traces import same_trace, trace


def test_trace_builds_the_knot_trace():
    built = trace(knots.from_name("3_1"), 2)
    assert built.framing == 2 and built.intersection_form.matrix == [[2]]
    assert trace(knots.from_name("4_1")).framing == 0  # default framing


def test_same_trace_agrees_with_itself_and_separates_distinct_knots():
    trefoil, figure_eight = knots.from_name("3_1"), knots.from_name("4_1")
    assert same_trace(trefoil, trefoil, validate="off")
    assert not same_trace(trefoil, figure_eight, validate="off")
