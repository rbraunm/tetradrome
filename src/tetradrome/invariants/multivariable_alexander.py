# SPDX-License-Identifier: Apache-2.0

"""The multivariable Alexander polynomial of a link, one variable per component.

From the Wirtinger presentation: a generator for each overstrand arc, a relation at each crossing,
and the Fox Jacobian abelianized by sending each generator to the variable of its component. A
crossing with incoming understrand on component u, overstrand on component o, gives the row
``in: t_o, out: -1, over: 1 - t_u`` for a positive crossing and ``in: 1, out: -t_o, over: t_u - 1``
for a negative one, so each row's ``sum of entry (t_component - 1)`` vanishes. Deleting one column
(a generator on component k) and one relation leaves a minor equal, up to a unit, to
``(t_k - 1)`` times the Alexander polynomial, which one exact division recovers (Torres). A knot
has one variable and no such factor.
"""
from __future__ import annotations

from ..algebra import laurent
from ..diagrams.links import component_count, oriented_components
from ..diagrams.model import PDCode
from ..diagrams.oriented import OrientedDiagram


def _wirtinger_arcs(pd: PDCode):
    """Union the two overstrand semi-arcs at each crossing; return (arc index, find, component)."""
    parent: dict = {}

    def find(label):
        parent.setdefault(label, label)
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    labels = {label for crossing in pd for label in crossing}
    for label in labels:
        find(label)
    for crossing in pd:
        parent[find(crossing[1])] = find(crossing[3])
    index = {arc: number for number, arc in enumerate(sorted({find(x) for x in labels}))}
    component = oriented_components(pd)[0]
    arc_component = {index[find(label)]: component[label] for label in labels}
    return index, find, arc_component, component


def alexander_matrix(pd: PDCode) -> tuple[list, dict]:
    """The abelianized Fox Jacobian of the Wirtinger presentation, and each column's component."""
    variables = component_count(pd)
    oriented = OrientedDiagram.from_link(pd)
    index, find, arc_component, component = _wirtinger_arcs(pd)
    size = len(index)
    one = laurent.constant(1, variables)
    rows = []
    for crossing_index, crossing in enumerate(pd):
        under_in = 0 if oriented.head[crossing[0]] == (crossing_index, 0) else 2
        incoming, outgoing = crossing[under_in], crossing[(under_in + 2) % 4]
        i, j, o = index[find(incoming)], index[find(outgoing)], index[find(crossing[1])]
        t_over = laurent.variable(arc_component[o], variables)
        t_under = laurent.variable(component[incoming], variables)
        row = [laurent.zero() for _ in range(size)]
        if oriented.signs[crossing_index] > 0:
            contributions = [(i, t_over), (j, laurent.constant(-1, variables)),
                             (o, laurent.add(one, laurent.negate(t_under)))]
        else:
            contributions = [(i, one), (j, laurent.negate(t_over)),
                             (o, laurent.add(t_under, laurent.negate(one)))]
        for column, value in contributions:
            row[column] = laurent.add(row[column], value)
        rows.append(row)
    return rows, arc_component


def multivariable_alexander(pd: PDCode) -> laurent.Laurent:
    """The Alexander polynomial in one variable per component, normalized up to a unit."""
    if not pd:
        return {(0,): 1}
    variables = component_count(pd)
    rows, arc_component = alexander_matrix(pd)
    size = len(rows[0])
    column = 0
    minor = [[rows[r][c] for c in range(size) if c != column] for r in range(len(rows) - 1)]
    determinant = laurent.determinant(minor) if minor else {(0,) * variables: 1}
    if variables >= 2:
        determinant = laurent.divide_by_variable_minus_one(determinant, arc_component[column])
    return laurent.normalized(determinant)
