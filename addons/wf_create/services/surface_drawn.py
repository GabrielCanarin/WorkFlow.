# The lines the user drew over the mesh, as guides for the quads. One drawn along a crease of the
# mesh moves onto it. Lengths are in quads.
from collections.abc import Sequence

import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from .polylines import (
    Line,
    point_tree,
    reflected,
    resampled,
    samples,
    smoothed,
    tangents,
)

# How far a drawn line goes to follow a corner, and how close two drawn lines may run.
_SNAP, _BESIDE = 1.0, 0.7
# Lines that run the same way, as the cosine between them. The others cross.
_SAME_WAY = 0.8
_STEP, _BLUR = 1 / 3, 3
_SHORTEST = 1.0
_SEAM_ROOM = 1.0
# The room a drawn line takes from the ones the mesh has: more from those that run the same way,
# some from those that cross it at a slant, and none from those that cross it straight.
_ROOM, _CROSSING_ROOM, _SLANTED, _SHORTEST_LEFT = 2.6, 1.6, 0.35, 4.0
# The least a wall faces the way a closed line on it does, as a cosine. One around a limb is seen
# from its side.
_ON_A_WALL, _LOOKS, _AROUND = 0.45, 48, 0.1
# A ring with a smaller radius than this has no room for the flow to go around inside it. One with
# more than this share of it so close to other lines stays in the flow, because their rows have to
# agree. The last is how near a mirror an end meets it.
_SMALL, _SHARED, _CLOSE, _MEETS = 5.0, 1 / 3, 2.5, 0.1
# Two closed lines are one when they are this close, beside how large they are.
_SAME_LINE = 0.25


def small_rings(
    lines: Sequence[Line], planes: Sequence[Plane], surface: BVHTree, quad: float
) -> tuple[list[Line], list[Line]]:
    # The rings around a place of a wall, like an elbow or an eye, that are only a few quads wide
    # and do not run beside other lines, and the lines that are left.
    small, others = [], []
    for number, line in enumerate(lines):
        ring = _whole_ring(line, planes, quad)
        beside = [*lines[:number], *lines[number + 1 :]]
        alone = (
            ring is not None
            and ring.length < 2 * numpy.pi * _SMALL * quad
            and _alone(ring, _mirrored_too(beside, planes), _CLOSE * quad)
            and _on_a_wall(ring, surface)
        )
        (small if alone else others).append(ring if alone else line)
    return small, others


def rings_apart(
    rings: Sequence[Line],
    drawn: Sequence[Line],
    planes: Sequence[Plane],
    surface: BVHTree,
    quad: float,
) -> list[Line]:
    # The small rings of the shape itself, like the rim of a disc, away from what the user drew. Of
    # those around the same place, on either side of a mirror, only the longest.
    apart: list[Line] = []
    for ring in sorted(rings, key=lambda ring: -ring.length):
        small, _ = small_rings([ring, *drawn], planes, surface, quad)
        known = [other for kept in apart for other in with_reflections(kept, planes)]
        radius = ring.length / (2 * numpy.pi)
        here = ring.points.mean(axis=0)
        if any(ring is line for line in small) and all(
            numpy.linalg.norm(line.points.mean(axis=0) - here) > radius for line in known
        ):
            apart.append(ring)
    return apart


def _whole_ring(line: Line, planes: Sequence[Plane], quad: float) -> Line | None:
    # A line with both ends on a mirror is a ring together with its reflection.
    if line.closed:
        return line
    for plane in planes:
        away = numpy.abs(line.points[:, plane.axis] - plane.place)
        if away[[0, -1]].max() < _MEETS * quad and away.max() > _SEAM_ROOM * quad:
            other = reflected(line.points[::-1], plane)
            return Line(numpy.concatenate((line.points, other[1:-1], line.points[:1])), True)
    return None


def _alone(ring: Line, others: Sequence[Line], room: float) -> bool:
    places, _ = samples(others, room / 4)
    if not len(places):
        return True
    tree = point_tree(places)
    around = resampled(ring, room / 4).points.tolist()
    return sum(tree.find(place)[2] < room for place in around) < _SHARED * len(around)


def _on_a_wall(line: Line, surface: BVHTree) -> bool:
    points = resampled(line, line.length / _LOOKS).points[:-1]
    middle = points.mean(axis=0)
    around = numpy.cross(points - middle, numpy.roll(points, -1, axis=0) - middle).sum(axis=0)
    around /= numpy.linalg.norm(around) + 1e-20
    normals = numpy.array([surface.find_nearest(place)[1] for place in points.tolist()])
    facing = float((normals @ around).mean())
    if abs(facing) <= _ON_A_WALL:
        return False
    # The wall goes on inside it. A line around a neck or the rim of a hole has none there.
    up = around * numpy.sign(facing)
    radius = float(numpy.linalg.norm(points - middle, axis=1).max())
    # Three places around the middle, because a ray that meets a vertex may go through.
    starts = middle + radius * up + _AROUND * (points[:: _LOOKS // 3] - middle)
    hits = [surface.ray_cast(start, -up, 2 * radius)[1] for start in starts.tolist()]
    return any(normal is not None and normal.dot(up) > 0 for normal in hits)


def on_the_side(lines: Sequence[Line], planes: Sequence[Plane]) -> tuple[list[Line], list[Line]]:
    # Closed lines, once each: those all on the side that is made, and those that cross a mirror,
    # made alike on both sides of it.
    inside = _once([part for line in lines if (part := _alike(line, planes))])
    whole = [all((_above(line, plane) > 0).all() for plane in planes) for line in inside]
    crossing = [line for line, apart in zip(inside, whole, strict=True) if not apart]
    return [line for line, apart in zip(inside, whole, strict=True) if apart], crossing


def with_reflections(line: Line, planes: Sequence[Plane]) -> list[Line]:
    return _once(_mirrored_too([line], planes))


def _mirrored_too(lines: Sequence[Line], planes: Sequence[Plane]) -> list[Line]:
    lines = list(lines)
    for plane in planes:
        lines += [Line(reflected(line.points, plane), line.closed) for line in lines]
    return lines


def _alike(line: Line, planes: Sequence[Plane]) -> Line | None:
    for plane in planes:
        if _above(line, plane).mean() < 0:
            line = Line(reflected(line.points, plane), True)
        if (_above(line, plane) < 0).any():
            half = max(_kept(line, plane), key=lambda part: part.length, default=None)
            if half is None:
                return None
            other = reflected(half.points[::-1], plane)
            line = Line(numpy.concatenate((half.points, other[1:-1], half.points[:1])), True)
    return line


def _once(lines: Sequence[Line]) -> list[Line]:
    kept: list[tuple[numpy.ndarray, float]] = []
    found = []
    for line in lines:
        middle, size = line.points[:-1].mean(axis=0), line.length / (2 * numpy.pi)
        room = _SAME_LINE * size
        if all(
            numpy.linalg.norm(middle - other) > room or abs(size - other_size) > room
            for other, other_size in kept
        ):
            kept.append((middle, size))
            found.append(line)
    return found


def _above(line: Line, plane: Plane) -> numpy.ndarray:
    return plane.side * (line.points[:, plane.axis] - plane.place)


def drawn_on_part(lines: Sequence[Line], planes: Sequence[Plane]) -> list[Line]:
    # Every reflection, as the user sees them, cut at the planes.
    lines = _mirrored_too(lines, planes)
    for plane in planes:
        lines = [part for line in lines for part in _kept(line, plane)]
    return lines


def guides(
    drawn: Sequence[Line], creases: Sequence[Line], planes: Sequence[Plane], quad: float
) -> list[Line]:
    # `drawn` is already on the part that is made.
    kept: list[Line] = []
    corners = samples(creases, _STEP * quad)
    for line in drawn:
        even = _snapped(resampled(line, _STEP * quad), corners, quad)
        kept += [
            part
            for free in _apart(even, samples(kept, _STEP * quad), _BESIDE * quad)
            for part in _off_the_planes(free, planes, quad)
            if part.length >= _SHORTEST * quad
        ]
    return kept


def on_part(lines: Sequence[Line], planes: Sequence[Plane], quad: float) -> list[Line]:
    # What of the lines is on the part that is made, but for what runs beside its cuts.
    for plane in planes:
        lines = [part for line in lines for part in _kept(line, plane)]
    return [part for line in lines for part in _off_the_planes(line, planes, quad)]


def beside_guides(lines: Sequence[Line], drawn: Sequence[Line], quad: float) -> list[Line]:
    # What is left of the lines found on the mesh where the user drew nothing: a drawn line says
    # where the row goes, and there is no room for two.
    others = samples(drawn, _STEP * quad)
    if not len(others[0]):
        return list(lines)
    tree, left = point_tree(others[0]), []
    for line in lines:
        even = resampled(line, _STEP * quad)
        found = [tree.find(place) for place in even.points.tolist()]
        nearest = numpy.array([index for _, index, _ in found])
        away = numpy.array([distance for *_, distance in found]) / quad
        alike = numpy.abs((others[1][nearest] * tangents(even)).sum(axis=1))
        taken = (alike > _SAME_WAY) & (away < _ROOM)
        taken |= (alike > _SLANTED) & (away < _CROSSING_ROOM)
        if not taken.any():
            left.append(line)
            continue
        left += [part for part in stretches(even, ~taken) if part.length >= _SHORTEST_LEFT * quad]
    return left


def _snapped(line: Line, corners: tuple[numpy.ndarray, numpy.ndarray], quad: float) -> Line:
    beside, nearest = _beside(line, corners, _SNAP * quad)
    if not beside.any():
        return line
    points = numpy.where(beside[:, None], corners[0][nearest], line.points)
    if line.closed:
        points[-1] = points[0]
    return smoothed(Line(points, line.closed), _BLUR)


def _apart(line: Line, others: tuple[numpy.ndarray, numpy.ndarray], room: float) -> list[Line]:
    # What is left of the line where no other runs along with it.
    beside, _ = _beside(line, others, room)
    return stretches(line, ~beside)


def _beside(
    line: Line, others: tuple[numpy.ndarray, numpy.ndarray], room: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    places, along = others
    if not len(places):
        return numpy.zeros(len(line.points), dtype=bool), numpy.zeros(len(line.points), dtype=int)
    tree = point_tree(places)
    found = [tree.find(place) for place in line.points.tolist()]
    nearest = numpy.array([index for _, index, _ in found])
    close = numpy.array([distance for *_, distance in found]) < room
    same_way = numpy.abs((along[nearest] * tangents(line)).sum(axis=1)) > _SAME_WAY
    return close & same_way, nearest


def _off_the_planes(line: Line, planes: Sequence[Plane], quad: float) -> list[Line]:
    # The cut of a mirror is an edge already, so nothing runs along it.
    free, along = numpy.ones(len(line.points), dtype=bool), tangents(line)
    for plane in planes:
        near = numpy.abs(line.points[:, plane.axis] - plane.place) < _SEAM_ROOM * quad
        free &= ~(near & (numpy.abs(along[:, plane.axis]) < 1 - _SAME_WAY))
    return stretches(line, free)


def stretches(line: Line, chosen: numpy.ndarray) -> list[Line]:
    if chosen.all():
        return [line]
    points = line.points
    if line.closed:
        # Starting at a gap, no stretch is cut in two.
        start = int(numpy.argmin(chosen[:-1]))
        points, chosen = numpy.roll(points[:-1], -start, axis=0), numpy.roll(chosen[:-1], -start)
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], chosen.astype(int), [0]))))
    return [Line(points[start:end]) for start, end in changes.reshape(-1, 2) if end - start > 1]


def _kept(line: Line, plane: Plane) -> list[Line]:
    above = _above(line, plane)
    if (above >= 0).all():
        return [line]
    # The places where it crosses go in between, exactly on the plane.
    crossing = numpy.flatnonzero(above[:-1] * above[1:] < 0)
    share = (above[crossing] / (above[crossing] - above[crossing + 1]))[:, None]
    places = line.points[crossing] * (1 - share) + line.points[crossing + 1] * share
    places[:, plane.axis] = plane.place
    points = numpy.insert(line.points, crossing + 1, places, axis=0)
    above = numpy.insert(above, crossing + 1, 0.0)
    return stretches(Line(points, line.closed), above >= 0)
