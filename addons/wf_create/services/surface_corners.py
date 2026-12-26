# The strong corners and creases of a shape as lines, told from the marks of use, and how much the
# surface bends along each one.
from collections.abc import Sequence
from itertools import pairwise

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import Line, point_tree, resampled, samples, tangents
from .surface_drawn import stretches
from .surface_lines import Reading, bent_lines, surface_curvature
from .surface_topology import Surface, unit

# Lengths are in quads. Lines are read closer than the ones that guide the flow alone: the two
# corners of a metal plate are less than a quad apart.
_BLUR = 2
_READING = Reading(
    weak_bend=0.22,
    clear_bend=0.31,
    shortest_piece=1.0,
    gap=5.0,
    ring_gap=10.0,
    facing=0.8,
    facing_near=0.5,
    detour=1.25,
)
_BEND, _SHORTEST = 0.6, 7.0
# Both sides of a scratch are at the same height and face the same way, however deep it is. This far
# to each side, a corner turns the surface by more degrees or lifts it by more of a quad.
_ASIDE, _TURN, _STEP = 1.5, 9.0, 0.12
# A line this long is no scratch. One as long as the second stands alone, and a shorter one has to
# end beside another.
_LONG, _ALONE, _MEETS = 18.0, 14.0, 2.0
# A line that comes back this close beside itself goes around a mark, which is half as long. Sooner
# than so far along it, it is only bending.
_BACK, _BENDING = 1.5, 4.0
# Past this a longer line is not a more important one.
_LONGEST = 40.0
_MOSTLY = 0.6
_STEP_ALONG = 1 / 4
# A corner rounded over more than a quad is only seen in quads so many times as wide. It has to turn
# the surface by so many degrees, and mostly run where no other line does.
_BROAD, _BROAD_BEND, _APART, _MOSTLY_FREE = (2.0, 3.0), 25.0, 1.5, 0.5
# A line is cut where it turns by more than about 32 degrees within these many half quads, right
# where it turns the most, and never twice in less than the second.
_REACH, _TURNING, _HALF, _SHARPER, _BETWEEN = 6, 32.0, 3, 0.75, 4
# In quads and in degrees: a piece this long is held however little it bends, and a shorter one has
# to bend this much.
_HELD_LONG, _HELD_BEND = 14.0, 35.0
# How far to each side the bend is read, in quads.
_BESIDE = 0.75
# As a cosine: two sides that face the same way.
_SAME = 0.99


def strong_corners(surface: Surface, quad: float) -> list[Line]:
    # The most important first.
    curvature, vertices = surface_curvature(surface, _BLUR), point_tree(surface.points)
    walls = surface.tree()
    found = []
    for line, bend in bent_lines(surface, curvature, quad, vertices, _READING):
        length = _reach(line, quad) / quad
        if bend < _BEND or length < _SHORTEST:
            continue
        if length > _LONG or _changes_sides(walls, line, quad):
            found.append((bend * min(length, _LONGEST), line))
    found.sort(key=lambda entry: -entry[0])
    return _connected([line for _, line in found], quad)


def broad_corners(surface: Surface, quad: float, known: Sequence[Line]) -> list[Line]:
    found: list[Line] = []
    walls, places = surface.tree(), samples(known, quad / 2)[0]
    for wide in (time * quad for time in _BROAD):
        lines = strong_corners(surface, wide)
        for line in sorted(lines, key=lambda line: -line.length):
            even = resampled(line, quad / 2)
            free = _away_from(places, even.points) > _APART * wide
            if free.mean() < _MOSTLY_FREE:
                continue
            parts = [
                part
                for part in stretches(even, free)
                if part.length > _SHORTEST * wide and bend_of(part, walls, wide) > _BROAD_BEND
            ]
            found += parts
            places = numpy.concatenate((places, *(part.points for part in parts)))
    return found


def held(lines: Sequence[Line], walls: BVHTree, quad: float) -> list[Line]:
    # The straight pieces of the lines that are worth a row of their own.
    return [
        piece
        for line in lines
        for piece in _pieces(line, quad)
        if piece.closed
        or piece.length > _HELD_LONG * quad
        or bend_of(piece, walls, quad) > _HELD_BEND
    ]


def bend_of(line: Line, walls: BVHTree, quad: float) -> float:
    # In degrees, from one side of the line to the other.
    bends, _ = _both_sides(walls, line, quad, _BESIDE)
    return float(numpy.median(bends))


def _pieces(line: Line, quad: float) -> list[Line]:
    points = resampled(line, quad / 2).points
    if line.closed or len(points) < 2 * _REACH + 2:
        return [line]
    sharp = numpy.zeros(len(points), dtype=bool)
    sharp[_REACH:-_REACH] = _cosines(points, _REACH) < numpy.cos(numpy.radians(_TURNING))
    turn = numpy.ones(len(points))
    turn[_HALF:-_HALF] = _cosines(points, _HALF)
    cuts: list[int] = []
    for run in numpy.split(numpy.arange(len(points)), numpy.flatnonzero(numpy.diff(sharp)) + 1):
        if not sharp[run[0]]:
            continue
        picked: list[int] = []
        for spot in run[turn[run].argsort()].tolist():
            if turn[spot] <= _SHARPER and all(abs(spot - other) > _BETWEEN for other in picked):
                picked.append(spot)
        cuts += sorted(picked)
    ends = [0, *cuts, len(points) - 1]
    return [
        Line(points[start : end + 1])
        for start, end in pairwise(ends)
        if end - start > _HALF or end == ends[-1]
    ]


def _cosines(points: numpy.ndarray, reach: int) -> numpy.ndarray:
    # Between the way to each point and the way on from it.
    ahead = unit(points[2 * reach :] - points[reach:-reach])
    return (ahead * unit(points[reach:-reach] - points[: -2 * reach])).sum(axis=1)


def _away_from(places: numpy.ndarray, points: numpy.ndarray) -> numpy.ndarray:
    # How far each point is from the nearest of the places.
    if not len(places):
        return numpy.full(len(points), numpy.inf)
    tree = point_tree(places)
    return numpy.array([tree.find(place)[2] for place in points.tolist()])


def _reach(line: Line, quad: float) -> float:
    if not line.closed:
        return line.length
    places = resampled(line, quad / 2).points
    apart = numpy.abs(numpy.subtract.outer(numpy.arange(len(places)), numpy.arange(len(places))))
    along = numpy.minimum(apart, len(places) - apart) * line.length / len(places)
    away = numpy.linalg.norm(places[:, None] - places[None], axis=2)
    beside = ((along > _BENDING * quad) & (away < _BACK * quad)).any(axis=1)
    return line.length / 2 if beside.mean() > _MOSTLY else line.length


def _changes_sides(walls: BVHTree, line: Line, quad: float) -> bool:
    turns, steps = _both_sides(walls, line, quad, _ASIDE)
    return bool(numpy.median(turns) > _TURN or numpy.median(steps) > _STEP * quad)


def _both_sides(
    walls: BVHTree, line: Line, quad: float, far: float
) -> tuple[list[float], list[float]]:
    # How much the surface turns, in degrees, and how high it steps, so many quads to each side.
    even = resampled(line, quad / 2)
    turns, steps = [], []
    for place, way in zip(even.points, tangents(even), strict=True):
        up = numpy.array(walls.find_nearest(place.tolist())[1])
        # On the edge itself the surface may face anywhere: what counts is the ground around it.
        for _ in range(2):
            aside = far * quad * numpy.cross(up, way)
            hits = [walls.find_nearest((place + shift).tolist()) for shift in (aside, -aside)]
            (left, left_up), (right, right_up) = (map(numpy.array, hit[:2]) for hit in hits)
            up = (left_up + right_up) / 2
            if left_up @ right_up > _SAME:
                # Exactly on an edge both may have found the same wall, and one looked past it.
                up = up + _past_the_edge(place, aside, left) + _past_the_edge(place, -aside, right)
        turns.append(float(numpy.degrees(numpy.arccos(numpy.clip(left_up @ right_up, -1, 1)))))
        steps.append(float(abs((left - right) @ up)))
    return turns, steps


def _past_the_edge(
    place: numpy.ndarray, aside: numpy.ndarray, found: numpy.ndarray
) -> numpy.ndarray:
    gap, reach = place + aside - found, numpy.linalg.norm(aside)
    away = numpy.linalg.norm(gap)
    return gap / away if away > reach / 2 else numpy.zeros(3)


def _connected(lines: list[Line], quad: float) -> list[Line]:
    sure = [line.closed or line.length > _ALONE * quad for line in lines]
    while any(sure) and not all(sure):
        places, _ = samples(
            [line for line, kept in zip(lines, sure, strict=True) if kept], _STEP_ALONG * quad
        )
        tree = point_tree(places)
        before = sum(sure)
        sure = [
            kept or min(tree.find(line.points[end])[2] for end in (0, -1)) < _MEETS * quad
            for line, kept in zip(lines, sure, strict=True)
        ]
        if sum(sure) == before:
            break
    return [line for line, kept in zip(lines, sure, strict=True) if kept]


def nearness(
    points: numpy.ndarray, lines: Sequence[Line], quad: float, whole: float, none: float
) -> numpy.ndarray:
    # 1 up to `whole` quads away from the lines, and less and less until 0 at `none`.
    away = _away_from(samples(lines, _STEP_ALONG * quad)[0], points) / quad
    share = numpy.clip((none - away) / (none - whole), 0, 1)
    return share * share * (3 - 2 * share)
