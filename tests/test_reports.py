# SPDX-License-Identifier: Apache-2.0

from tetradrome import invariants, knots
from tetradrome.reports import environment, knot_report, results_table


def test_results_table_has_a_row_per_result():
    results = invariants.compute_all(knots.from_name("5_2"),
                                     ["determinant", "signature", "jones_polynomial"],
                                     validate="off")
    table = results_table(results.values())
    assert len(table.splitlines()) == 2 + len(results)
    assert "`determinant`" in table and "`jones_polynomial`" in table


def test_knot_report_covers_every_invariant_grouped():
    text = knot_report(knots.from_name("8_19"), validate="off")
    assert text.startswith("# 8_19")
    for heading in ("## Classical", "## Polynomials", "## Knot Floer", "## Khovanov", "## Covers",
                    "## Sliceness obstructions"):
        assert heading in text
    # Every supported invariant appears as a table row.
    for name in invariants.supported():
        assert f"`{name}`" in text
    # 8_19 is not slice: its smooth 4-genus bound shows.
    assert "Smooth 4-genus" in text and "not slice, smoothly or topologically" in text


def test_the_report_names_what_checked_each_value():
    text = knot_report(knots.from_name("3_1"), validate="off")
    assert "Agrees with" in text and "Method" in text
    assert "tetradrome-native" in environment(
        invariants.compute(knots.from_name("3_1"), "determinant", validate="off"))


def test_a_slice_knot_report_does_not_claim_sliceness():
    text = knot_report(knots.from_name("6_1"), validate="off")
    assert "does not show that it is slice" in text
    assert "At least **0**" in text
