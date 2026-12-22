# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest

from tetradrome import invariants, knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines.floer import grid_store, hfk_hat

TIER0 = ["3_1", "4_1", "8_19"]
FLOER = ["knot_floer_homology", "ozsvath_szabo_tau", "three_genus", "fibered", "epsilon",
         "l_space_knot"]
ON_THE_GRID = ["knot_floer_homology", "ozsvath_szabo_tau", "three_genus", "fibered"]


@pytest.mark.parametrize("name", TIER0)
@pytest.mark.parametrize("invariant", FLOER)
def test_native_floer_matches_knotinfo_raw_under_strict(invariant, name):
    result = invariants.compute(knots.from_name(name), invariant)
    assert result.value == ki.known_answer(name, invariant)
    assert result.validation.verdict("knot_floer_homology") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.validation.is_validated
    assert not result.validation.has_disagreement


def test_nu_is_checked_by_the_computed_oracle_alone():
    right, left = knots.from_name("3_1"), knots.from_braid([-1, -1, -1])
    results = [invariants.compute(knot, "nu") for knot in (right, left)]
    assert [result.value for result in results] == [1, 0]
    for result in results:
        assert result.validation.verdict("knot_floer_homology") == "pass"
        assert result.validation.verdict("knotinfo") == "not_run"


@pytest.mark.parametrize("word,l_space", [
    ([1, 2] * 4, True),       # T(3, 4)
    ([1, 2] * 5, True),       # T(3, 5)
    ([-1, -2] * 4, True),     # the mirror of T(3, 4): the surgery is on the mirror
    ([1, -2, 1, -2], False),  # the figure eight
    ([1, 1, 1, 2, -1, 2], False),
])
def test_l_space_knots(word, l_space):
    assert invariants.compute(knots.from_braid(word), "l_space_knot").value is l_space


def test_compute_all_shares_calculations_and_agrees_with_compute():
    knot = knots.from_name("5_2")
    names = ["knot_floer_homology", "three_genus", "fibered", "ozsvath_szabo_tau", "nu", "epsilon",
             "l_space_knot", "jones_polynomial"]
    results = invariants.compute_all(knot, names)
    assert list(results) == names
    for name, result in results.items():
        alone = invariants.compute(knot, name)
        assert result.value == alone.value
        assert result.provenance.method == alone.provenance.method
        assert result.validation == alone.validation
        assert len(result.provenance.computation.jobs) == 1
    jobs = {name: results[name].provenance.computation.jobs for name in names}
    assert jobs["knot_floer_homology"] == jobs["three_genus"] == jobs["fibered"]
    assert jobs["ozsvath_szabo_tau"] == jobs["nu"] == jobs["epsilon"] == jobs["l_space_knot"]
    assert len({job for each in jobs.values() for job in each}) == 3


def test_compute_all_computes_everything_by_default():
    results = invariants.compute_all(knots.from_name("4_1"), validate="off")
    assert sorted(results) == sorted(invariants.supported())


def test_known_scalar_floer_values():
    # 8_19 = T(3,4): tau = 3, genus = 3 in KnotInfo's raw chirality; 3_1 genus = 1
    # (genus is chirality-free).
    assert invariants.compute(knots.from_name("8_19"), "ozsvath_szabo_tau").value == 3
    assert invariants.compute(knots.from_name("8_19"), "three_genus").value == 3
    assert invariants.compute(knots.from_name("3_1"), "three_genus").value == 1


def test_grid_provenance_records_the_libraries_its_kernels_run_on():
    result = invariants.compute(knots.from_name("3_1"), "knot_floer_homology", engine="grid")
    assert result.provenance.backend == "tetradrome-native"
    assert result.provenance.method == "grid_hfk_hat"
    assert result.provenance.inputs == "pd_code"
    from tetradrome.engines.floer.differential_jit import HAVE_NUMBA

    expected = ["python", "numpy", "numba"] if HAVE_NUMBA else ["python", "numpy"]
    assert [name for name, _ in result.provenance.library_versions] == expected
    assert result.validation.d_squared_check == "not_applicable"


def test_floer_method_labels_per_invariant_and_engine():
    trefoil = knots.from_name("3_1")
    labels = {(invariant, engine): invariants.compute(trefoil, invariant, engine=engine)
              .provenance.method
              for invariant in ON_THE_GRID for engine in ("auto", "grid")}
    assert labels == {
        ("knot_floer_homology", "auto"): "bordered_hfk_hat",
        ("three_genus", "auto"): "bordered_hfk_genus",
        ("fibered", "auto"): "bordered_hfk_fibered",
        ("ozsvath_szabo_tau", "auto"): "bordered_complex_tau",
        ("knot_floer_homology", "grid"): "grid_hfk_hat",
        ("three_genus", "grid"): "grid_hfk_genus",
        ("fibered", "grid"): "grid_hfk_fibered",
        ("ozsvath_szabo_tau", "grid"): "grid_filtered_tau",
    }


@pytest.mark.parametrize("name", ["3_1", "6_2", "8_19", "8_20"])
def test_both_engines_give_the_same_floer_values(name):
    knot = knots.from_name(name)
    for invariant in ON_THE_GRID:
        chosen = invariants.compute(knot, invariant, validate="off")
        named = invariants.compute(knot, invariant, validate="off", engine="grid")
        assert chosen.value == named.value == ki.known_answer(name, invariant)


def test_the_provenance_says_whether_the_engine_was_chosen_or_named():
    knot = knots.from_name("4_1")
    assert invariants.compute(knot, "knot_floer_homology").provenance.engine_choice == (
        "automatic")
    for engine in ("grid", "bordered"):
        result = invariants.compute(knot, "knot_floer_homology", engine=engine)
        assert result.provenance.engine_choice == "named"
        assert result.provenance.method == f"{engine}_hfk_hat"
    assert invariants.compute(knot, "homfly_polynomial").provenance.engine_choice is None


def test_the_bordered_engine_records_its_morse_presentation():
    from tetradrome.diagrams.morse import morse_diagram

    pd = knots.from_name("7_4").pd_code
    result = invariants.compute(knots.from_name("7_4"), "knot_floer_homology", validate="off")
    source = result.provenance.presentation
    assert source.diagram == reduced(pd)
    assert source.morse == morse_diagram(reduced(pd))
    assert source.widest == max(source.morse.widths())
    assert [record.kind for record in result.provenance.computation.jobs] == [
        "invariant.bordered_hfk_hat"]


def test_naming_an_engine_that_cannot_answer_raises():
    with pytest.raises(ValueError, match="does not compute epsilon"):
        invariants.compute(knots.from_name("3_1"), "epsilon", engine="grid")
    with pytest.raises(ValueError, match="does not compute jones_polynomial; it comes from: scan, cube"):
        invariants.compute(knots.from_name("3_1"), "jones_polynomial", engine="grid")
    with pytest.raises(ValueError, match="engine must be one of"):
        invariants.compute(knots.from_name("3_1"), "knot_floer_homology", engine="szabo")


def test_floer_off_returns_full_provenance_without_validators():
    result = invariants.compute(
        knots.from_name("3_1"), "knot_floer_homology", validate="off"
    )
    assert result.validation.validators == ()
    assert result.value == ki.known_answer("3_1", "knot_floer_homology")
    assert result.provenance.method == "bordered_hfk_hat"


def test_grid_provenance_records_the_grid_and_where_it_came_from():
    result = invariants.compute(knots.from_name("5_2"), "knot_floer_homology", validate="off",
                                engine="grid")
    grid = result.provenance.presentation
    assert grid.diagram == reduced(knots.from_name("5_2").pd_code)
    assert grid.size == 7
    assert grid.source in ("built", "stored")
    assert grid.generator == grid_store.generator_stamp()
    assert result.value == hfk_hat(grid.grid)
    again = invariants.compute(knots.from_name("5_2"), "knot_floer_homology", validate="off",
                               engine="grid")
    assert again.provenance.presentation.source == "stored"
    assert again.provenance.presentation.built_at == grid.built_at
    assert again.provenance.presentation.o_markers == grid.o_markers


def test_provenance_records_every_job_the_calculation_ran():
    from tetradrome.engines.floer import grading_histogram
    from tetradrome.engines.floer.scheduling import whole_knot_graph
    from tetradrome.scheduler import calibration_store

    result = invariants.compute(knots.from_name("6_2"), "knot_floer_homology", validate="off",
                                engine="grid")
    computation = result.provenance.computation
    grid = result.provenance.presentation.grid
    graph, _ = whole_knot_graph(grid, grading_histogram(grid))
    # The histogram run's jobs, then the calculation's.
    assert len(computation.jobs) == len({record.job for record in computation.jobs})
    assert {repr(job.key) for job in graph.jobs()} <= {record.job for record in computation.jobs}
    kinds = {record.kind for record in computation.jobs}
    assert any(kind.startswith("f2.reduce.") for kind in kinds)
    assert {record.placement for record in computation.jobs} <= {
        "inline", "cpu_pinned", "cpu_unpinned", "gpu"}
    for record in computation.jobs:
        assert record.seconds >= 0
        assert (record.cpus == ()) == (record.placement == "inline")
    assert computation.source == calibration_store.software_identity()["source"]
    assert computation.machine["nodes"]


def test_floer_of_an_unnamed_pd_code_is_validated_by_the_computed_oracle():
    raw = knots.from_pd(knots.from_name("3_1").pd_code)
    result = invariants.compute(raw, "knot_floer_homology")
    assert result.value == ki.known_answer("3_1", "knot_floer_homology")
    assert result.validation.verdict("knot_floer_homology") == "pass"


@pytest.mark.parametrize("name", ["3_1", "5_2", "8_19"])
def test_floer_of_a_braid_is_the_knot_s_with_its_chirality(name):
    braid = knots.from_braid(ki.braid_word(name))
    for invariant in ("knot_floer_homology", "ozsvath_szabo_tau"):
        result = invariants.compute(braid, invariant, validate="off")
        assert result.value == ki.known_answer(name, invariant)
        assert result.provenance.inputs == "braid_word"
