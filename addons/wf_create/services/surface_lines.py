# The creases and corners of a surface as lines: where it bends the most across them, joined over
# short gaps. Lengths are in quads, so the same shape gives the same lines at any size.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, smoothed, tangents
from .surface_paths import Roads, cheapest_path
from .surface_topology import (
    Surface,
    connected_labels,
    cross,
    half_edges,
    neighbour_lists,
    neighbour_mean,
    unit,
    vertex_sum,
)

_CURVATURE_BLUR = 4
_CLEAR_SHARE = 0.4
_TIE_BREAKER = 1e-6 * numpy.array((0.61, 0.53, 0.59))
_PIECE_BLUR = 6
_LINE_BLUR = 12
_RING_GAP_SHARE = 0.12
_BRIDGE_VISITS = 4_000
_BRIDGE_BEND = 0.15
# Lines closer than this would leave no room for a whole quad between them.
_APART = 2.5
# A line pointing at the seam by more than this (the cosine) crosses it instead of running beside.
_ALONG_SEAM = 0.7
_MIN_RING, _MIN_OPEN = 6.0, 10.0
_RING_BEND, _OPEN_BEND = 0.3, 0.33
# A ring that keeps at least this share of its way clear of other lines stays closed.
_WHOLE_RING = 0.97


@dataclass(frozen=True)
class Reading:
    # What counts as a line. It starts where the surface turns `weak_bend` (radians) per quad and
    # has a stretch of `clear_bend`. A right-angled corner comes out near 0.4, because the blur
    # spreads it over the quads beside it.
    weak_bend: float = 0.2
    clear_bend: float = 0.3
    shortest_piece: float = 5.0
    # Two ends this close are one line that the detail interrupted; a ring may miss a longer
    # stretch. They have to face each other, as a cosine, and less so when they almost touch.
    gap: float = 8.0
    ring_gap: float = 25.0
    facing: float = 0.35
    facing_near: float = -0.3
    # How much longer than the gap the way over it may be.
    detour: float = 1.6


_READING = Reading()


@dataclass(frozen=True)
class Curvature:
    # The bends of the surface at each vertex, from the most concave to the most convex, and the
    # direction of each one in the columns.
    bends: numpy.ndarray
    directions: numpy.ndarray


@dataclass(frozen=True)
class _Grid:
    points: numpy.ndarray
    neighbours: list[list[int]]
    nearest: KDTree


def surface_curvature(surface: Surface, blur: int = _CURVATURE_BLUR) -> Curvature:
    triangles, normals, areas = surface.triangles, surface.normals, surface.areas
    count = len(surface.points)
    corners, weights = triangles.ravel(), numpy.repeat(areas, 3)
    at_vertex = unit(vertex_sum(count, corners, numpy.repeat(normals * areas[:, None], 3, axis=0)))
    bends = _triangle_bends(surface, at_vertex) * areas[:, None]
    total = vertex_sum(count, corners, numpy.repeat(bends, 3, axis=0))
    tensor = total / numpy.maximum(numpy.bincount(corners, weights, count), 1e-30)[:, None]
    for _ in range(blur):
        tensor = 0.5 * tensor + 0.5 * neighbour_mean(tensor, surface.edges.pairs)
    flatten = numpy.eye(3) - at_vertex[:, :, None] * at_vertex[:, None, :]
    return Curvature(*numpy.linalg.eigh(flatten @ tensor.reshape(-1, 3, 3) @ flatten))


def _triangle_bends(surface: Surface, at_vertex: numpy.ndarray) -> numpy.ndarray:
    # Each triangle's bend explains, as well as it can, how the normal turns along its edges.
    points, triangles = surface.points, surface.triangles
    across = unit(points[triangles[:, 1]] - points[triangles[:, 0]])
    along = cross(surface.normals, across)
    rows, turns = [], []
    for corner in range(3):
        start, end = triangles[:, corner], triangles[:, (corner + 1) % 3]
        step, turn = points[end] - points[start], at_vertex[end] - at_vertex[start]
        u, v = (step * across).sum(axis=1), (step * along).sum(axis=1)
        nothing = numpy.zeros_like(u)
        rows += [numpy.stack((u, v, nothing), axis=1), numpy.stack((nothing, u, v), axis=1)]
        turns += [(turn * across).sum(axis=1), (turn * along).sum(axis=1)]
    equations, results = numpy.stack(rows, axis=1), numpy.stack(turns, axis=1)
    normal_equations = numpy.einsum("fki,fkj->fij", equations, equations)
    normal_equations += 1e-9 * (surface.areas.mean() + 1e-30) * numpy.eye(3)
    right_side = numpy.einsum("fki,fk->fi", equations, results)[..., None]
    a, b, c = numpy.linalg.solve(normal_equations, right_side)[..., 0].T
    flat = numpy.stack((a, b, b, c), axis=1).reshape(-1, 2, 2)
    frame = numpy.stack((across, along), axis=2)
    return numpy.einsum("fai,fij,fbj->fab", frame, flat, frame).reshape(-1, 9)


def crease_lines(
    surface: Surface, curvature: Curvature, quad: float, seam: numpy.ndarray | None = None
) -> list[Line]:
    # The most important first. No two run side by side with less than two quads between them, nor
    # beside the seam of a mirror, whose vertices are given: it is a line of its own.
    points = surface.points
    beside = point_tree(points[seam]) if seam is not None and len(seam) else None
    vertices = point_tree(points)
    found = bent_lines(surface, curvature, quad, vertices)
    strongest = numpy.maximum(curvature.bends[:, 2], -curvature.bends[:, 0]) * quad
    parts = [part for line, _ in found for part in _off_the_seam(line, beside, quad)]
    return _spaced_out(parts, vertices, strongest, quad)


def bent_lines(
    surface: Surface,
    curvature: Curvature,
    quad: float,
    vertices: KDTree,
    reading: Reading = _READING,
) -> list[tuple[Line, float]]:
    # Every one, however close to the others, and how much the surface bends along it.
    points = surface.points
    grid = _Grid(points, neighbour_lists(len(points), surface.edges.pairs), vertices)
    found = []
    for side in (1, -1):
        bend = side * curvature.bends[:, 2 if side > 0 else 0] * quad
        direction = curvature.directions[:, :, 2 if side > 0 else 0]
        pieces = _crests(surface, bend, direction, quad, reading)
        for line in _joined(grid, pieces, bend, quad, reading):
            along = [vertices.find(place)[1] for place in line.points.tolist()]
            found.append((line, float(numpy.median(bend[along]))))
    return found


def _off_the_seam(line: Line, seam: KDTree | None, quad: float) -> list[Line]:
    if seam is None:
        return [line]
    even = resampled(line, quad / 3)
    near = [seam.find(place) for place in even.points.tolist()]
    close = numpy.array([distance for *_, distance in near]) < _APART * quad
    across = unit(numpy.array([place[:] for place, *_ in near]) - even.points)
    running = numpy.abs((across * tangents(even)).sum(axis=1)) < _ALONG_SEAM
    free = ~(close & running)
    if free.all():
        return [line]
    return [Line(even.points[run]) for run in _runs(free) if run.stop - run.start > 1]


def _crests(
    surface: Surface,
    bend: numpy.ndarray,
    direction: numpy.ndarray,
    quad: float,
    reading: Reading,
) -> list[Line]:
    # A crest crosses an edge where the bend stops growing along its own direction.
    points, triangles = surface.points, surface.triangles
    slope = numpy.zeros((len(triangles), 3))
    for corner in range(3):
        opposite = points[triangles[:, (corner + 2) % 3]] - points[triangles[:, (corner + 1) % 3]]
        slope += cross(surface.normals, opposite) * bend[triangles[:, corner], None]
    corners = triangles.ravel()
    slope = vertex_sum(len(points), corners, numpy.repeat(slope / 2, 3, axis=0))
    # On a clean shape the crest falls exactly on the vertices, where the growth has no sign.
    slope += _TIE_BREAKER * numpy.abs(slope).max()
    growth = (slope * direction).sum(axis=1)

    # One number for both ends sorts many times faster than the pair.
    ends = numpy.sort(half_edges(triangles), axis=1).astype(numpy.int64)
    pairs, edge_of = numpy.unique(ends[:, 0] * len(points) + ends[:, 1], return_inverse=True)
    first, second = numpy.divmod(pairs, len(points))
    same_way = numpy.where((direction[first] * direction[second]).sum(axis=1) < 0, -1, 1)
    here, there = growth[first], growth[second] * same_way
    step = points[second] - points[first]
    peak = here * (step * direction[first]).sum(axis=1) > 0
    peak |= -there * (step * direction[second] * same_way[:, None]).sum(axis=1) > 0
    share = numpy.abs(here) / (numpy.abs(here) + numpy.abs(there) + 1e-30)
    strength = (1 - share) * bend[first] + share * bend[second]
    crossed = (here * there < 0) & peak & (numpy.minimum(bend[first], bend[second]) > 0)
    crossed &= strength > reading.weak_bend
    places = points[first] * (1 - share)[:, None] + points[second] * share[:, None]

    edge_of = edge_of.reshape(-1, 3)
    through = crossed[edge_of]
    passing = through.sum(axis=1) == 2
    links = edge_of[passing][through[passing]].reshape(-1, 2)
    lengths = numpy.linalg.norm(places[links[:, 0]] - places[links[:, 1]], axis=1)
    piece = connected_labels(len(pairs), links[:, 0], links[:, 1])[links[:, 0]]
    total = numpy.bincount(piece, lengths, len(pairs))[piece]
    clear = lengths * (strength[links].mean(axis=1) > reading.clear_bend)
    clear = numpy.bincount(piece, clear, len(pairs))[piece]
    kept = links[(total >= reading.shortest_piece * quad) & (clear >= _CLEAR_SHARE * total)]
    return [smoothed(line, _PIECE_BLUR) for line in _walked(places, kept)]


def _walked(places: numpy.ndarray, links: numpy.ndarray) -> list[Line]:
    around: dict[int, list[int]] = {}
    for one, other in links.tolist():
        around.setdefault(one, []).append(other)
        around.setdefault(other, []).append(one)
    used: set[tuple[int, int]] = set()
    lines = []
    # Ends and forks first, so that only rings are left to start in the middle.
    for start in sorted(around, key=lambda place: len(around[place]) == 2):
        for following in around[start]:
            if (min(start, following), max(start, following)) in used:
                continue
            chain, before, here = [start], start, following
            while True:
                used.add((min(before, here), max(before, here)))
                chain.append(here)
                if len(around[here]) != 2 or here == start:
                    break
                one, other = around[here]
                before, here = here, other if one == before else one
                if (min(before, here), max(before, here)) in used:
                    break
            lines.append(Line(places[chain], chain[0] == chain[-1]))
    return lines


def _joined(
    grid: _Grid, pieces: list[Line], bend: numpy.ndarray, quad: float, reading: Reading
) -> list[Line]:
    # The bridge over a gap follows the strongest bend left there.
    costs = (1 + 3 * numpy.exp(-numpy.maximum(bend, 0) / _BRIDGE_BEND)).tolist()
    roads = Roads(grid.points.tolist(), grid.neighbours)
    # The ends that were not joined are looked at again each time others are.
    known: dict[tuple[int, int], list[int] | None] = {}
    rings = [line for line in pieces if line.closed]
    open_lines = [line for line in pieces if not line.closed]
    while open_lines:
        used: set[int] = set()
        created = []
        for (one, one_end), (other, other_end) in _facing_ends(open_lines, quad, reading):
            if one in used or other in used:
                continue
            first, second = open_lines[one].points, open_lines[other].points
            first = first if one_end else first[::-1]
            second = second[::-1] if other_end else second
            start, goal = (grid.nearest.find(place)[1] for place in (first[-1], second[0]))
            if (start, goal) not in known:
                known[start, goal] = cheapest_path(roads, start, goal, costs, _BRIDGE_VISITS)
            path = known[start, goal]
            if path is None:
                continue
            bridge = Line(grid.points[path])
            straight = max(float(numpy.linalg.norm(first[-1] - second[0])), quad)
            if bridge.length > reading.detour * straight:
                continue
            used |= {one, other}
            if one == other:
                rings.append(
                    Line(numpy.concatenate((first, grid.points[path[1:-1]], first[:1])), True)
                )
            else:
                created.append(Line(numpy.concatenate((first, grid.points[path[1:-1]], second))))
        if not used:
            break
        open_lines = [line for index, line in enumerate(open_lines) if index not in used] + created
    return rings + open_lines


def _facing_ends(
    lines: list[Line], quad: float, reading: Reading
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    # Pairs of ends that point at each other, the best match first: (line, 0 start or 1 end).
    names, places, outward = [], [], []
    for index, line in enumerate(lines):
        even = resampled(line, quad / 2).points
        reach = min(4, len(even) - 1)
        for end, (tip, inside) in enumerate(((0, reach), (-1, -1 - reach))):
            names.append((index, end))
            places.append(even[tip])
            outward.append(even[tip] - even[inside])
    away = unit(numpy.array(outward))
    tree = point_tree(numpy.array(places))
    matches = []
    for one, place in enumerate(places):
        for _, other, distance in tree.find_range(place, reading.ring_gap * quad):
            if other <= one:
                continue
            limit = reading.gap * quad
            if names[one][0] == names[other][0]:
                length = lines[names[one][0]].length
                if length < reading.gap * quad:
                    continue
                limit = max(limit, min(_RING_GAP_SHARE * length, reading.ring_gap * quad))
            if distance > limit:
                continue
            between = (places[other] - place) / max(distance, 1e-20)
            facing = away[one] @ between, -(away[other] @ between)
            needed = reading.facing if distance > quad else reading.facing_near
            if min(facing) >= needed or distance < 1e-9 * quad:
                matches.append((distance * (5 - 2 * sum(facing)), one, other))
    return [(names[one], names[other]) for _, one, other in sorted(matches)]


def _spaced_out(
    lines: Sequence[Line], vertices: KDTree, bend: numpy.ndarray, quad: float
) -> list[Line]:
    ranked = []
    for line in lines:
        even = smoothed(resampled(line, quad / 3), _LINE_BLUR)
        nearest = (vertices.find_n(place, 4) for place in even.points.tolist())
        bends = numpy.array([max(bend[index] for _, index, _ in found) for found in nearest])
        weight = float(numpy.median(bends)) * min(line.length / quad, 40)
        ranked.append((weight * (1.5 if line.closed else 1), even, bends))
    ranked.sort(key=lambda entry: -entry[0])

    kept: list[Line] = []
    for _, whole, bends in ranked:
        line, chosen = _with_room(whole, kept, quad)
        shortest, weakest = (_MIN_RING, _RING_BEND) if line.closed else (_MIN_OPEN, _OPEN_BEND)
        if len(line.points) < 4 or line.length < shortest * quad:
            continue
        if numpy.median(bends[chosen]) >= weakest:
            kept.append(line)
    return kept


def _with_room(line: Line, others: list[Line], quad: float) -> tuple[Line, slice]:
    # The longest stretch of the line that runs away from the others, and where it is.
    free = numpy.ones(len(line.points), dtype=bool)
    if others:
        taken = point_tree(numpy.concatenate([other.points for other in others]))
        gaps = [taken.find(place)[2] for place in line.points.tolist()]
        free = numpy.array(gaps) > _APART * quad
    if line.closed and free.mean() >= _WHOLE_RING:
        return line, slice(None)
    stretch = max(_runs(free), key=lambda run: run.stop - run.start, default=slice(0, 0))
    return Line(line.points[stretch]), stretch


def _runs(chosen: numpy.ndarray) -> list[slice]:
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], chosen.astype(int), [0]))))
    return [slice(*run) for run in changes.reshape(-1, 2).tolist()]
