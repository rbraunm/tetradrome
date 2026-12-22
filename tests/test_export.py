# SPDX-License-Identifier: Apache-2.0

import json

from tetradrome import invariants, knots


def test_a_result_exports_to_json_with_its_provenance_and_validation():
    result = invariants.compute(knots.from_name("3_1"), "jones_polynomial", validate="off")
    record = invariants.result_to_dict(result)
    assert record["knot"] == "3_1"
    assert record["invariant"] == "jones_polynomial"
    assert record["value"] == [1, [1, 0, 1, -1]]
    assert record["provenance"]["backend"] == "tetradrome-native"
    assert record["provenance"]["method"] == "bracket_scan"
    assert dict(record["provenance"]["library_versions"])["python"]
    assert record["provenance"]["computation"]["jobs"][0]["kind"].startswith("invariant.")
    # Round-trips through JSON unchanged.
    assert json.loads(invariants.result_to_json(result)) == record


def test_a_bigraded_group_value_survives_json():
    result = invariants.compute(knots.from_name("4_1"), "khovanov_homology", validate="off")
    record = invariants.result_to_dict(result)
    pairs = {tuple(key): value for key, value in record["value"]}
    assert pairs == result.value
    assert json.loads(invariants.result_to_json(result))["value"]


def test_the_validators_are_recorded():
    result = invariants.compute(knots.from_name("3_1"), "determinant", validate="soft")
    record = invariants.result_to_dict(result)
    oracles = {v["oracle"]: v["verdict"] for v in record["validation"]["validators"]}
    assert oracles.get("knotinfo") == "pass"
    assert record["validation"]["d_squared_check"] in ("pass", "not_applicable")
    assert json.dumps(record)


def test_off_mode_exports_an_empty_validator_list():
    result = invariants.compute(knots.from_name("5_2"), "signature", validate="off")
    record = invariants.result_to_dict(result)
    assert record["validation"]["validators"] == []
    assert record["value"] == result.value
