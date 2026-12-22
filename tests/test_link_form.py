# SPDX-License-Identifier: Apache-2.0

import re

import pytest

import database_knotinfo
from tetradrome import knots
from tetradrome.invariants import link_form
from tetradrome.invariants.seifert import canonical_alexander


def _braid(notation):
    inner = notation[notation.index("{", 1) + 1:notation.rindex("}")]
    return [int(x) for x in re.findall(r"-?\d+", inner)]


def _rows():
    out = []
    for r in database_knotinfo.link_list(proper_links=True):
        if not (isinstance(r, dict) and r.get("name") != "Name"):
            continue
        notation = str(r.get("braid_notation") or "")
        if "{" not in notation:
            continue
        out.append((r, _braid(notation)))
    return out


def _alexander(r):
    vector = str(r.get("alexander_polynomial_vector") or "")
    if "{" not in vector:
        return None
    numbers = [int(x) for x in re.findall(r"-?\d+", vector)]
    return canonical_alexander(numbers[2:]) if len(numbers) > 2 else None


ROWS = _rows()
SAMPLE = ROWS[::70]


def test_the_hopf_link_in_both_orientations():
    positive, negative = [-1, -1], [1, 1]
    assert link_form.components(positive) == 2 and link_form.components(negative) == 2
    assert link_form.determinant(positive) == link_form.determinant(negative) == 2
    # The two orientations of the Hopf link have opposite signature.
    assert link_form.signature(positive) == 1
    assert link_form.signature(negative) == -1
    assert link_form.nullity(positive) == 0


@pytest.mark.parametrize("row", SAMPLE, ids=[r["name"] for r, _ in SAMPLE])
def test_link_seifert_invariants_match_linkinfo(row):
    data, word = row
    assert link_form.components(word) == int(data["components"])
    assert str(link_form.determinant(word)) == str(data["determinant"])
    assert str(link_form.signature(word)) == str(data["signature"])
    assert str(link_form.nullity(word)) == str(data["nullity"])
    expected = _alexander(data)
    if expected is not None:
        assert canonical_alexander(list(link_form.alexander_polynomial(word))) == expected


def test_the_whole_braid_table_agrees():
    checked = det = sig = nul = comp = alex = 0
    for data, word in ROWS:
        checked += 1
        det += str(link_form.determinant(word)) == str(data["determinant"])
        sig += str(link_form.signature(word)) == str(data["signature"])
        nul += str(link_form.nullity(word)) == str(data["nullity"])
        comp += link_form.components(word) == int(data["components"])
        expected = _alexander(data)
        alex += expected is None or canonical_alexander(
            list(link_form.alexander_polynomial(word))) == expected
    assert checked > 4000
    assert det == sig == nul == comp == alex == checked


def test_link_from_braid_builds_a_link_diagram():
    hopf = knots.link_from_braid([-1, -1])
    assert knots.components(hopf) == 2
    assert abs(knots.linking_matrix(hopf)[0][1]) == 1
