# SPDX-License-Identifier: Apache-2.0

import re

import pytest

import database_knotinfo
from tetradrome.diagrams import links, pd
from tetradrome.diagrams.link_reduction import canonical, reduced_link
from tetradrome.diagrams.reduction import reduced


def _rows():
    out = []
    for r in database_knotinfo.link_list(proper_links=True):
        if not (isinstance(r, dict) and r.get("pd_notation_vector") and r.get("name") != "Name"):
            continue
        try:
            number = int(r["crossing_number"])
        except (TypeError, ValueError):
            continue
        out.append((r, number))
    return out


def _pd(vector):
    numbers = [int(x) for x in re.findall(r"-?\d+", vector)]
    return pd.normalize(tuple(tuple(numbers[i:i + 4]) for i in range(0, len(numbers), 4)))


def _abs_linking(matrix):
    return sorted(abs(matrix[i][j]) for i in range(len(matrix)) for j in range(i + 1, len(matrix)))


ROWS = _rows()
SMALL = [r for r, n in ROWS if n <= 7][::4]


@pytest.mark.parametrize("row", SMALL, ids=[r["name"] for r in SMALL])
def test_canonical_is_idempotent_and_reduction_keeps_the_link(row):
    diagram = _pd(row["pd_notation_vector"])
    once = canonical(diagram)
    assert canonical(once) == once
    cut = reduced_link(diagram)
    assert links.component_count(cut) == links.component_count(diagram)
    assert _abs_linking(links.linking_matrix(cut)) == _abs_linking(links.linking_matrix(diagram))
    # These are minimal alternating diagrams, so reduction removes nothing.
    assert len(cut) == int(row["crossing_number"])


def test_every_relabelling_of_a_link_has_one_canonical_form():
    diagram = _pd(next(r["pd_notation_vector"] for r, _ in ROWS if r["name"] == "L4a1{0}"))
    target = canonical(diagram)
    for start in range(1, 2 * len(diagram)):
        rotated = pd.normalize(tuple(tuple((x - 1 + start) % (2 * len(diagram)) + 1 for x in c)
                                     for c in diagram))
        assert canonical(rotated) == target


def test_reduced_dispatches_to_the_link_path():
    hopf = _pd("{{4,2,3,1},{2,4,1,3}}")
    assert reduced(hopf) == canonical(hopf)
    assert links.component_count(reduced(hopf)) == 2

