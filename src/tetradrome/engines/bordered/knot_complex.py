# SPDX-License-Identifier: Apache-2.0

"""The knot Floer complex over F2[U, V]/(UV) (arXiv:1707.00597) and what it determines."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

from ...algebra.complex import GradedComplex
from ...algebra.reduce_f2_packed import pack_columns
from ...algebra.reduce_reference import f2_kernel, f2_rank, homology
from ...errors import TetradromeError
from .algebra import unpack
from .type_d import TypeD

_ONE = 1 << 1


def _reduced(columns) -> dict:
    """Pivots of the span of ``columns``, each keyed by its leading index."""
    pivots: dict = {}
    for column in columns:
        vector = set(column)
        while vector:
            lead = max(vector)
            if lead not in pivots:
                pivots[lead] = vector
                break
            vector ^= pivots[lead]
    return pivots


class _Localized:
    """C with one of U, V set to 0 and the other to 1; its homology must be F2 in degree 0."""

    def __init__(self, complex_: KnotComplex, keep, degree):
        self.degree = [degree(maslov, alexander) for maslov, alexander in complex_.gradings]
        self.out = [[] for _ in complex_.gradings]
        for source, target, u, v in complex_.arrows:
            if keep(u, v):
                self.out[source].append(target)
        by_degree: dict = defaultdict(list)
        for generator, value in enumerate(self.degree):
            by_degree[value].append(generator)
        index = {generator: position for members in by_degree.values()
                 for position, generator in enumerate(members)}
        ranks = {value: f2_rank(pack_columns([index[t] for t in self.out[g]] for g in members))
                 for value, members in by_degree.items()}
        dimensions = {value: len(members) - ranks[value] - ranks.get(value + 1, 0)
                      for value, members in by_degree.items()}
        if {value: dimension for value, dimension in dimensions.items() if dimension} != {0: 1}:
            raise TetradromeError(f"the knot complex's reduction to HF-hat of the three-sphere "
                                  f"has homology {dimensions}, not F2 in degree 0.")
        self.index = {generator: index[generator] for generator in by_degree[0]}
        self.rows = {generator: index[generator] for generator in by_degree[-1]}
        self.boundaries = _reduced([[index[t] for t in self.out[g]] for g in by_degree[1]])


def _itself(generator: int) -> int:
    return generator


def _first(levels, good) -> int:
    """The first level that is ``good``."""
    for level in levels:
        if good(level):
            return level
    raise TetradromeError("no Alexander level carries the class of HF-hat.")


def _reaches(sources: list, out, rows: dict, image_of, target: _Localized) -> bool:
    """Whether a cycle on ``sources`` maps to a degree-0 cycle of ``target`` that bounds nothing."""
    columns = []
    for source in sources:
        if any(t not in rows for t in out(source)):
            raise TetradromeError("an arrow of the knot complex leaves its degree.")
        columns.append(frozenset(rows[t] for t in out(source)))
    for relation in f2_kernel(columns):
        vector: set = set()
        for position in relation:
            image = image_of(sources[position])
            if image is not None:
                vector ^= {target.index[image]}
        while vector:
            pivot = target.boundaries.get(max(vector))
            if pivot is None:
                return True
            vector ^= pivot
    return False


@dataclass(frozen=True)
class KnotComplex:
    """Generators graded (maslov, alexander) and arrows ``(source, target, u, v)`` with u v = 0."""

    gradings: tuple
    arrows: tuple

    def __post_init__(self):
        size = len(self.gradings)
        seen = set()
        for source, target, u, v in self.arrows:
            if not (0 <= source < size and 0 <= target < size) or u < 0 or v < 0 or u * v:
                raise TetradromeError(f"({source}, {target}, U^{u} V^{v}) is not an arrow of a "
                                      f"complex over F2[U, V]/(UV) on {size} generators.")
            if (source, target) in seen:
                raise TetradromeError(f"two arrows run from {source} to {target}.")
            seen.add((source, target))
            (maslov, alexander), (onward, reached) = self.gradings[source], self.gradings[target]
            if reached != alexander + u - v or onward != maslov - 1 + 2 * u:
                raise TetradromeError(f"the arrow {source} -> {target} is not homogeneous.")
        out = defaultdict(list)
        for source, target, u, v in self.arrows:
            out[source].append((target, u, v))
        for source in range(size):
            total: set = set()
            for middle, u, v in out[source]:
                for target, onward_u, onward_v in out[middle]:
                    if not (u + onward_u and v + onward_v):
                        total ^= {(target, u + onward_u, v + onward_v)}
            if total:
                raise TetradromeError(f"d^2 is not zero at generator {source}.")

    @classmethod
    def from_type_d(cls, typed: TypeD) -> KnotComplex:
        """The complex of the curved type D structure above the global minimum."""
        algebra = typed.algebra
        if not algebra.curved or algebra.strands != 2 or algebra.occupied != 1:
            raise TetradromeError(f"the terminal module pairs with the curved B(2, 1), not "
                                  f"{algebra}.")
        (up,) = algebra.upward
        gradings = []
        for generator in range(len(typed)):
            if typed.idempotents[generator] != _ONE:
                raise TetradromeError("a generator above the global minimum is off the "
                                      "idempotent {1}.")
            if typed.alexander[generator] % 2:
                raise TetradromeError("a generator above the global minimum has a "
                                      "half-integral Alexander grading.")
            gradings.append((typed.maslov[generator], typed.alexander[generator] // 2))
        arrows = []
        for source in range(len(typed)):
            for target, coefficient in typed.arrows[source].items():
                if len(coefficient) != 1:
                    raise TetradromeError(f"the arrow {source} -> {target} carries "
                                          f"{len(coefficient)} terms.")
                (element,) = coefficient
                doubled = unpack(element.weights, 2)
                arrows.append((source, target, doubled[up] // 2, doubled[1 - up] // 2))
        return cls(tuple(gradings), tuple(arrows))

    @property
    def horizontal(self) -> tuple:
        """The U arrows ``(source, target, u)``."""
        return tuple((source, target, u) for source, target, u, _ in self.arrows if u)

    @property
    def vertical(self) -> tuple:
        """The V arrows ``(source, target, v)``."""
        return tuple((source, target, v) for source, target, _, v in self.arrows if v)

    def dual(self) -> KnotComplex:
        """Hom(C, R): the complex of the mirror (Proposition 10.3)."""
        return KnotComplex(tuple((-maslov, -alexander) for maslov, alexander in self.gradings),
                           tuple((target, source, u, v)
                                 for source, target, u, v in self.arrows))

    def hat_ranks(self) -> dict:
        """HFK-hat ``{(maslov, alexander): rank}``: the homology at U = V = 0."""
        members: dict = defaultdict(lambda: defaultdict(list))
        place = {}
        for generator, (maslov, alexander) in enumerate(self.gradings):
            place[generator] = len(members[alexander][-maslov])
            members[alexander][-maslov].append(generator)
        unit = defaultdict(list)
        for source, target, u, v in self.arrows:
            if not u and not v:
                unit[source].append(target)
        ranks: dict = defaultdict(int)
        for alexander, by_degree in members.items():
            maps = {}
            for degree, sources in by_degree.items():
                columns = [[place[target] for target in unit[source]] for source in sources]
                if any(columns):
                    maps[degree] = columns
            dimensions = {degree: len(sources) for degree, sources in by_degree.items()}
            for degree, rank in homology(GradedComplex(dimensions, maps)).items():
                ranks[(-degree, alexander)] += rank
        return dict(ranks)

    @cached_property
    def _vertical(self) -> _Localized:
        return _Localized(self, lambda u, v: not u, lambda maslov, alexander: maslov)

    @cached_property
    def _horizontal(self) -> _Localized:
        return _Localized(self, lambda u, v: not v,
                          lambda maslov, alexander: maslov - 2 * alexander)

    def _levels(self) -> range:
        alexanders = [alexander for _, alexander in self.gradings]
        return range(min(alexanders), max(alexanders) + 1)

    def _tau_pair(self) -> tuple:
        """tau from the vertical complex and the paper's tau from the horizontal one."""
        vertical, horizontal = self._vertical, self._horizontal
        least = _first(self._levels(), lambda level: _reaches(
            [g for g in vertical.index if self.gradings[g][1] <= level],
            vertical.out.__getitem__, vertical.rows, _itself, vertical))
        largest = _first(reversed(self._levels()), lambda level: _reaches(
            [g for g in horizontal.index if self.gradings[g][1] >= level],
            horizontal.out.__getitem__, horizontal.rows, _itself, horizontal))
        return least, -largest

    def _a_hat(self, level: int) -> dict:
        """The arrows of A-hat at ``level``, whose homology is a spin-c part of large surgery's."""
        out = defaultdict(list)
        for source, target, u, v in self.arrows:
            alexander = self.gradings[source][1]
            if (not u or alexander >= level) and (not v or alexander <= level):
                out[source].append(target)
        return out

    def large_surgery_ranks(self) -> dict:
        """The rank of HF-hat of a large positive surgery in each spin-c structure, by level."""
        size = len(self.gradings)
        ranks = {}
        for level in self._levels():
            out = self._a_hat(level)
            boundary = f2_rank(pack_columns([out[g] if g in out else () for g in range(size)]))
            ranks[level] = size - 2 * boundary
        return ranks

    def is_l_space_knot(self) -> bool:
        """Whether a surgery on the knot or its mirror is an L-space."""
        return any(set(knot.large_surgery_ranks().values()) == {1}
                   for knot in (self, self.dual()))

    def _v_candidates(self, s: int) -> set:
        """Candidate V_s: the even gradings >= 0 of H(A-hat_s), halved. The true 2 V_s is one of
        them (the tower's top); the others are torsion shadows the UV=0 complex cannot tell apart."""
        out = self._a_hat(s)
        key = [2 * max(0, alexander - s) - maslov for maslov, alexander in self.gradings]
        members: dict = defaultdict(list)
        for generator, value in enumerate(key):
            members[value].append(generator)
        place = {g: position for group in members.values() for position, g in enumerate(group)}
        dimensions = {value: len(group) for value, group in members.items()}
        maps = {}
        for value, group in members.items():
            columns = [[place[t] for t in out.get(g, ())] for g in group]
            if any(columns):
                maps[value] = columns
        ranks = homology(GradedComplex(dimensions, maps))
        return {value // 2 for value, rank in ranks.items() if rank and value >= 0 and value % 2 == 0}

    def local_h_invariants(self) -> list:
        """``[V_0, V_1, ...]`` down to the last nonzero one, certified from the UV=0 complex.

        V_s is one of the even-degree candidates of H(A-hat_s). It is pinned by exact constraints --
        V_s = 0 for s >= genus, V_s > 0 where the vertical hat projection vanishes (``_reaches_at``),
        and V_s - V_{s+1} in {0, 1} -- swept down from the genus. When the constraints leave more
        than one candidate, V_s is not determined by the UV=0 complex (it needs the full F2[U, V]
        tower), and this raises rather than guess.
        """
        genus = max((alexander for _, alexander in self.gradings), default=0)
        if genus <= 0:
            return [0]
        candidates = {}
        for s in range(genus + 1):
            allowed = {0} if s >= genus else self._v_candidates(s)
            if s < genus and not self._reaches_at(s, True):
                allowed = allowed - {0}
            candidates[s] = allowed
        values = {genus: 0}
        for s in range(genus - 1, -1, -1):
            pinned = candidates[s] & {values[s + 1], values[s + 1] + 1}
            if len(pinned) != 1:
                raise TetradromeError(
                    f"V_{s} is not determined by the UV=0 complex (candidates {sorted(candidates[s])}, "
                    f"consistent with V_{s + 1}={values[s + 1]} are {sorted({values[s + 1], values[s + 1] + 1})}); "
                    f"this knot needs the full F2[U, V] tower.")
            values[s] = next(iter(pinned))
        sequence = [values[s] for s in range(genus + 1)]
        while len(sequence) > 1 and sequence[-1] == 0:
            sequence.pop()
        return sequence

    def _reaches_at(self, level: int, from_below: bool) -> bool:
        """Whether H_0 of A-hat at ``level`` maps onto HF-hat."""
        out = self._a_hat(level)
        degree = [maslov - 2 * max(0, alexander - level) for maslov, alexander in self.gradings]
        top = 0 if from_below else 2 * level
        sources = [g for g, value in enumerate(degree) if value == top]
        rows = {g: position for position, g in enumerate(
            g for g, value in enumerate(degree) if value == top - 1)}
        if from_below:
            return _reaches(sources, out.__getitem__, rows,
                            lambda g: g if self.gradings[g][1] <= level else None,
                            self._vertical)
        return _reaches(sources, out.__getitem__, rows,
                        lambda g: g if self.gradings[g][1] >= level else None, self._horizontal)

    def _nu_pair(self) -> tuple:
        """nu from the vertical complex and the paper's nu from the horizontal one."""
        least = _first(self._levels(), lambda level: self._reaches_at(level, True))
        largest = _first(reversed(self._levels()), lambda level: self._reaches_at(level, False))
        return least, -largest

    def tau(self) -> int:
        """tau, by two definitions that must agree."""
        value, paper = self._tau_pair()
        if value != paper:
            raise TetradromeError(f"tau is {value} from the vertical complex and {paper} from "
                                  f"the horizontal one.")
        return value

    def nu(self) -> int:
        """nu, by two definitions that must agree."""
        value, paper = self._nu_pair()
        if value != paper:
            raise TetradromeError(f"nu is {value} from the vertical complex and {paper} from "
                                  f"the horizontal one.")
        tau = self.tau()
        if not tau <= value <= tau + 1:
            raise TetradromeError(f"nu = {value} is not tau = {tau} or tau + 1.")
        return value

    def epsilon(self) -> int:
        """Hom's epsilon, by (11.2)."""
        mirror = self.dual()
        tau, mirror_tau = self.tau(), mirror.tau()
        if mirror_tau != -tau:
            raise TetradromeError(f"the dual complex has tau {mirror_tau}, not {-tau}.")
        value = (tau - self.nu()) - (mirror_tau - mirror.nu())
        if value not in (-1, 0, 1):
            raise TetradromeError(f"epsilon = {value} is not -1, 0 or 1.")
        return value
