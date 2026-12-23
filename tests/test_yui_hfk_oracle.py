# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

from tetradrome import knots
from tetradrome.invariants import compute
from tetradrome.backends import yui_hfk_adapter
from tetradrome.engines.floer.grid_store import knot_grid
from tetradrome.engines.floer.tmodified import upsilon_at
from tetradrome.fourmanifolds.surgery import large_surgery_d_invariants

pytestmark = pytest.mark.skipif(not yui_hfk_adapter.is_available(),
                                reason="yhf (yui-hfk) not on PATH")


@pytest.mark.parametrize("name,points", [
    ("3_1", {Fraction(1): Fraction(-1)}),
    ("5_2", {Fraction(1): Fraction(-1)}),
    ("8_19", {Fraction(1, 2): Fraction(-3, 2), Fraction(2, 3): Fraction(-2), Fraction(1): Fraction(-2)}),
])
def test_native_upsilon_matches_yui_hfk(name, points):
    grid = knot_grid(knots.from_name(name).pd_code).grid
    for t, _ in points.items():
        assert upsilon_at(grid, t) == yui_hfk_adapter.upsilon_at(grid, t)


def test_the_non_thin_knot_agrees_across_its_breakpoints():
    grid = knot_grid(knots.from_name("8_19").pd_code).grid
    for t in (Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(1), Fraction(4, 3)):
        assert upsilon_at(grid, t) == yui_hfk_adapter.upsilon_at(grid, t)


@pytest.mark.parametrize("name,slope", [
    ("3_1", 7), ("5_1", 9), ("8_19", 15),   # L-space knots (torsion-coefficient V_i)
    ("6_1", 3), ("6_2", 5), ("7_4", 3),      # thin, non-L-space (staircase V_i)
    ("9_42", 5), ("10_139", 9),              # thick: certified V_i from the UV=0 complex
])
def test_large_surgery_d_invariants_match_yui_hfk(name, slope):
    knot = knots.from_name(name)
    native = large_surgery_d_invariants(knot, slope, validate="off")
    grid = knot_grid(knot.pd_code).grid
    oracle = yui_hfk_adapter.d_invariants(grid, slope)
    assert {i: Fraction(v) for i, v in native.items()} == oracle


@pytest.mark.parametrize("name", ["3_1", "5_2", "6_2", "7_4", "8_19"])
def test_native_hfk_ranks_match_yui_hfk(name):
    knot = knots.from_name(name)
    native = compute(knot, "knot_floer_homology", validate="off").value
    oracle = yui_hfk_adapter.hfk_ranks(knot_grid(knot.pd_code).grid)
    assert {key: rank for key, rank in native.items() if rank} == oracle


@pytest.mark.parametrize("name,slope", [
    ("5_1", 1), ("5_1", 2), ("8_19", 1), ("8_19", 3), ("10_124", 2),   # below the large-surgery range
])
def test_small_surgery_d_invariants_match_yui_hfk(name, slope):
    from tetradrome.fourmanifolds.surgery import surgery_d_invariants
    knot = knots.from_name(name)
    native = surgery_d_invariants(knot, slope)
    grid = knot_grid(knot.pd_code).grid
    oracle = yui_hfk_adapter.d_invariants(grid, slope)
    assert {i: Fraction(v) for i, v in native.items()} == oracle


@pytest.mark.parametrize("name,slope", [("3_1", -7), ("5_1", -9), ("8_19", -5)])
def test_negative_surgery_d_invariants_match_yui_hfk(name, slope):
    from tetradrome.fourmanifolds.surgery import surgery_d_invariants
    knot = knots.from_name(name)
    native = surgery_d_invariants(knot, slope)
    grid = knot_grid(knot.pd_code).grid
    oracle = yui_hfk_adapter.d_invariants(grid, slope)
    assert {i: Fraction(v) for i, v in native.items()} == oracle


@pytest.mark.parametrize("name", ["3_1", "5_1", "8_19", "6_2"])
@pytest.mark.parametrize("slope", ["5/2", "7/3", "11/4", "-5/2"])
def test_rational_surgery_d_invariants_match_yui_hfk(name, slope):
    from tetradrome.fourmanifolds.surgery import surgery_d_invariants
    knot = knots.from_name(name)
    native = surgery_d_invariants(knot, Fraction(slope))
    grid = knot_grid(knot.pd_code).grid
    oracle = yui_hfk_adapter.d_invariants(grid, slope)
    assert {i: Fraction(v) for i, v in native.items()} == oracle


@pytest.mark.parametrize("name", ["10_132", "10_145", "10_154", "10_161", "11n_19", "11n_38"])
def test_thick_knot_v_invariants_match_yui_hfk(name):
    # Thick (non-thin) knots whose V_i the UV=0 complex still pins; confirmed against the full
    # complex, so the UV=0 computation is not just right for thin and L-space knots.
    from tetradrome.fourmanifolds.surgery import local_h_invariants, surgery_d_invariants
    knot = knots.from_name(name)
    slope = 2 * len(local_h_invariants(knot)) + 3
    native = surgery_d_invariants(knot, slope)
    grid = knot_grid(knot.pd_code).grid
    oracle = yui_hfk_adapter.d_invariants(grid, slope)
    assert {i: Fraction(value) for i, value in native.items()} == oracle
