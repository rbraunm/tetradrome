# SPDX-License-Identifier: Apache-2.0

import json

from tetradrome.invariants import export


def test_build_collects_invariants_with_provenance():
    roster = export.build(["3_1", "4_1"], ["determinant", "signature", "jones_polynomial"],
                          validate="off")
    assert roster.validate == "off"
    assert roster.invariants == ("determinant", "signature", "jones_polynomial")
    assert [row["name"] for row in roster.knots] == ["3_1", "4_1"]
    trefoil = roster.knots[0]["invariants"]
    assert trefoil["determinant"]["value"] == 3
    assert trefoil["determinant"]["provenance"]["backend"] == "tetradrome-native"
    assert trefoil["determinant"]["provenance"]["method"]
    assert isinstance(trefoil["signature"]["value"], int)


def test_save_writes_json_that_round_trips(tmp_path):
    roster = export.build(["3_1"], ["determinant", "jones_polynomial"], validate="off")
    path = tmp_path / "roster.json"
    export.save(roster, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["validate"] == "off"
    assert loaded["environment"]["python"]
    assert loaded["invariants"] == ["determinant", "jones_polynomial"]
    determinant = loaded["knots"][0]["invariants"]["determinant"]
    assert determinant["value"] == 3
    # the Jones polynomial (low, coefficients) survives as JSON
    assert isinstance(loaded["knots"][0]["invariants"]["jones_polynomial"]["value"], list)


def test_khovanov_bidegree_keys_serialize_and_round_trip(tmp_path):
    roster = export.build(["3_1"], ["rational_khovanov_homology"], validate="off")
    path = tmp_path / "khovanov.json"
    export.save(roster, path)
    value = json.loads(path.read_text(encoding="utf-8"))["knots"][0]["invariants"][
        "rational_khovanov_homology"]["value"]
    # each entry is [[h, q], rank]; the trefoil's rational Khovanov has four generators
    assert all(len(entry) == 2 and len(entry[0]) == 2 for entry in value)
    assert sum(rank for _, rank in value) == 4


def test_invariants_list_matches_list_supported():
    from tetradrome import invariants
    assert invariants.list() == invariants.list_supported()


def test_normalize_gives_the_reduced_diagram():
    from tetradrome import knots
    normalized = knots.normalize(knots.from_name("3_1"))
    assert len(normalized.pd_code) == 3   # the trefoil reduces to three crossings


def test_build_sets_a_content_hash_over_the_roster_content():
    first = export.build(["3_1"], ["determinant"], validate="off")
    again = export.build(["3_1"], ["determinant"], validate="off")
    # the hash is a property of the content, so two identical builds agree
    assert first.content_hash == again.content_hash
    assert len(first.content_hash) == 64
    # a different roster hashes differently
    other = export.build(["4_1"], ["determinant"], validate="off")
    assert other.content_hash != first.content_hash


def test_save_then_load_round_trips_and_keeps_the_hash(tmp_path):
    roster = export.build(["3_1", "4_1"], ["determinant", "signature"], validate="off")
    path = tmp_path / "roster.json"
    export.save(roster, path)
    back = export.load(path)
    assert back.content_hash == roster.content_hash
    assert back.validate == "off"
    assert back.invariants == ("determinant", "signature")
    assert [row["name"] for row in back.knots] == ["3_1", "4_1"]
    assert back.knots[0]["invariants"]["determinant"]["value"] == 3


def test_load_raises_when_the_content_was_changed(tmp_path):
    roster = export.build(["3_1"], ["determinant"], validate="off")
    path = tmp_path / "roster.json"
    export.save(roster, path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["knots"][0]["invariants"]["determinant"]["value"] = 999
    path.write_text(json.dumps(document), encoding="utf-8")
    try:
        export.load(path)
        assert False, "a tampered roster must not load"
    except ValueError as error:
        assert "content hash mismatch" in str(error)
