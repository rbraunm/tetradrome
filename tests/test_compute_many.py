# SPDX-License-Identifier: Apache-2.0

from tetradrome import invariants, knots


def test_list_supported_names_the_engines():
    listing = invariants.list_supported()
    assert set(listing) == set(invariants.supported())
    assert listing["jones_polynomial"] == ("scan", "cube")
    assert listing["homfly_polynomial"] == ("scan",)
    assert listing["determinant"] == ("diagram", "braid")
    assert listing["nu"] == ("bordered",)


def test_compute_many_matches_computing_each_alone():
    names = ["determinant", "signature", "jones_polynomial", "arf_invariant"]
    table = [knots.from_name(n) for n in ("3_1", "4_1", "5_2", "6_2")]
    many = invariants.compute_many(table, names, validate="off")
    assert len(many) == len(table)
    for knot, found in zip(table, many):
        assert list(found) == names
        for name in names:
            assert found[name].value == invariants.compute(knot, name, validate="off").value


def test_invariants_from_one_calculation_share_it_within_a_knot():
    table = [knots.from_name("3_1"), knots.from_name("4_1")]
    many = invariants.compute_many(table, ["nu", "epsilon", "ozsvath_szabo_tau"], validate="off")
    for found in many:
        jobs = [found[name].provenance.computation.jobs for name in found]
        assert jobs[0] == jobs[1] == jobs[2]  # one shared bordered complex
        assert [job.kind for job in jobs[0]] == ["invariant.bordered_complex"]
    assert many[0]["nu"].provenance.computation.jobs != many[1]["nu"].provenance.computation.jobs


def test_validation_rides_along():
    (found,) = invariants.compute_many([knots.from_name("3_1")], ["determinant"], validate="soft")
    assert found["determinant"].validation.verdict("knotinfo") == "pass"


def test_every_default_invariant_of_a_small_knot_computes_in_one_run():
    (found,) = invariants.compute_many([knots.from_name("5_2")], validate="off")
    assert set(found) == set(invariants.supported())
    assert found["three_genus"].value == 1
