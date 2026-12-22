# SPDX-License-Identifier: Apache-2.0

"""The box tensor product (arXiv:1603.06559, sections 2.5 and 2.7)."""
from __future__ import annotations

from typing import NamedTuple

from ...errors import TetradromeError
from .type_d import TypeD


class Generator(NamedTuple):
    kind: str
    left: int
    right: int


def box(bimodule, typed: TypeD) -> TypeD:
    """``bimodule`` box-tensored with ``typed``: a type D structure over the bimodule's output."""
    if bimodule.upper != typed.algebra:
        raise TetradromeError(f"the bimodule takes {bimodule.upper}, the type D structure is over "
                              f"{typed.algebra}.")
    product = TypeD(bimodule.lower)
    index: dict = {}
    for source in range(len(typed)):
        for generator in bimodule.generators(typed.idempotents[source]):
            if generator.right != typed.idempotents[source]:
                raise TetradromeError(f"generator {generator} does not sit over idempotent "
                                      f"{typed.idempotents[source]}.")
            index[(generator, source)] = product.add_generator(
                generator.left, bimodule.maslov(generator) + typed.maslov[source],
                bimodule.alexander(generator) + typed.alexander[source])
    limit = bimodule.input_limit(typed)
    outgoing = [list(typed.terms(source)) for source in range(len(typed))]
    for (generator, source), start in index.items():
        frontier = {(bimodule.start(generator), source)}
        for _ in range(limit + 1):
            following: set = set()
            for state, current in frontier:
                for element, target in bimodule.emit(state):
                    end = index.get((target, current))
                    if end is None:
                        raise TetradromeError(f"an operation ends at {target}, which is not "
                                              f"over the idempotent of generator {current}.")
                    product.toggle(start, element, end)
                if not bimodule.accepts_more(state):
                    continue
                for element, onward in outgoing[current]:
                    advanced = bimodule.advance(state, element)
                    if advanced is not None:
                        following ^= {(advanced, onward)}
            frontier = following
            if not frontier:
                break
        else:
            raise TetradromeError(f"paths of more than {limit} inputs stay live in the tensor "
                                  f"product: the diagram is not a knot or a bound is wrong.")
    return product
