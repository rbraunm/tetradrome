# SPDX-License-Identifier: Apache-2.0

"""Gauss and Dowker-Thistlethwaite codes as PD codes."""
from __future__ import annotations

from .model import PDCode
from .oriented import OrientedDiagram
from .reduction import relabellings


def _visits(code) -> tuple[dict, dict]:
    """The two times each crossing is met, and whether it is met as the overstrand first."""
    times: dict = {}
    for time, entry in enumerate(code):
        times.setdefault(abs(entry), []).append(time)
    for crossing, met in times.items():
        if crossing == 0 or len(met) != 2 or code[met[0]] != -code[met[1]]:
            raise ValueError(f"a Gauss code names each crossing once over and once under; "
                             f"{crossing} is at places {[time + 1 for time in met]}.")
    return times, {crossing: code[met[0]] > 0 for crossing, met in times.items()}


def _signs_up_to_mirror(code) -> dict:
    """The crossing signs a plane curve with this code can have, the first crossing positive."""
    times, over_first = _visits(code)

    def interlaced(one, other):
        first, second = times[one]
        return (first < times[other][0] < second) != (first < times[other][1] < second)

    meets = {one: {other for other in times if other != one and interlaced(one, other)}
             for one in times}
    # How the second pass crosses the first. Interlaced crossings settle each other's: found on, and
    # tested against, KnotInfo's diagrams, and the plane diagram it gives is checked below.
    start = abs(code[0])
    turn, waiting = {start: 1}, [start]
    while waiting:
        one = waiting.pop()
        for other in meets[one]:
            shared = len(meets[one] & meets[other]) + times[one][0] + times[other][0]
            value = turn[one] if shared % 2 else -turn[one]
            if other not in turn:
                turn[other] = value
                waiting.append(other)
            elif turn[other] != value:
                raise ValueError("no plane diagram has this code.")
    if len(turn) < len(times):
        raise ValueError("the code is a connected sum's and does not say which way each summand is "
                         "turned; give the crossing signs, or each summand on its own.")
    signs = {one: value if over_first[one] else -value for one, value in turn.items()}
    return {one: sign * signs[start] for one, sign in signs.items()}


def pd_from_gauss(code, signs=None, first_positive=None) -> PDCode:
    """A signed Gauss code: +k where the knot passes over crossing k, -k where under.

    The code alone also describes the mirror image, so give ``signs``, ``{k: 1 or -1}``, or say
    whether the first crossing met is positive.
    """
    code = [int(entry) for entry in code]
    if not code:
        raise ValueError("the Gauss code is empty.")
    if (signs is None) == (first_positive is None):
        raise ValueError("a Gauss code does not tell a knot from its mirror image: give the crossing "
                         "signs or first_positive, and not both.")
    times, _ = _visits(code)
    if signs is None:
        chosen = _signs_up_to_mirror(code)
        signs = chosen if first_positive else {one: -sign for one, sign in chosen.items()}
        # Turning every sign keeps which strand is over, so this is another curve in the plane.
    if set(signs) != set(times) or not set(signs.values()) <= {1, -1}:
        raise ValueError(f"signs must be 1 or -1 for each of the crossings {sorted(times)}.")
    arcs = len(code)
    crossings = []
    for crossing, met in times.items():
        under, over = sorted(met, key=lambda time: code[time])
        under_in, over_in = under + 1, over + 1
        under_out, over_out = under_in % arcs + 1, over_in % arcs + 1
        crossings.append((under_in, over_out, under_out, over_in) if signs[crossing] > 0
                         else (under_in, over_in, under_out, over_out))
    diagram = OrientedDiagram(crossings, [signs[crossing] for crossing in times])
    if len(diagram.faces) != len(crossings) + 2:
        raise ValueError("no plane diagram has this code with these crossing signs.")
    return relabellings(crossings)[0]


def pd_from_dt(code, first_positive: bool) -> PDCode:
    """A Dowker-Thistlethwaite code; an entry is negative where the odd label is on the under pass."""
    code = [int(entry) for entry in code]
    evens = sorted(abs(entry) for entry in code)
    if not code or evens != list(range(2, 2 * len(code) + 1, 2)):
        raise ValueError(f"a Dowker-Thistlethwaite code of {len(code)} entries lists the even "
                         f"numbers from 2 to {2 * len(code)}, each once, with signs.")
    gauss = [0] * (2 * len(code))
    for index, entry in enumerate(code):
        over_at_odd = 1 if entry > 0 else -1
        gauss[2 * index] = over_at_odd * (index + 1)
        gauss[abs(entry) - 1] = -over_at_odd * (index + 1)
    return pd_from_gauss(gauss, first_positive=first_positive)


def gauss_code(pd: PDCode) -> tuple[tuple[int, ...], dict]:
    """The Gauss code from arc 1, crossings numbered as they are met, and the crossing signs."""
    diagram = OrientedDiagram.from_pd(pd)
    names: dict = {}
    code = []
    for arc in range(1, 2 * len(pd) + 1):
        index, position = diagram.head[arc]
        name = names.setdefault(index, len(names) + 1)
        code.append(-name if position == 0 else name)
    return tuple(code), {name: diagram.signs[index] for index, name in names.items()}


def dt_code(pd: PDCode) -> tuple[int, ...]:
    """The Dowker-Thistlethwaite code from arc 1."""
    code, _ = gauss_code(pd)
    times: dict = {}
    for time, entry in enumerate(code, start=1):
        times.setdefault(abs(entry), []).append(time)
    entries = {}
    for met in times.values():
        odd, even = sorted(met, key=lambda time: time % 2 == 0)
        if odd % 2 == even % 2:
            raise ValueError("the diagram is not in the plane: a crossing has two labels of one "
                             "parity.")
        entries[odd] = even if code[odd - 1] > 0 else -even
    return tuple(entries[odd] for odd in sorted(entries))
