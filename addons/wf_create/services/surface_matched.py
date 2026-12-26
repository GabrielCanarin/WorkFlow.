# Which rows of quads already run along the corners of the shape, so that they can sit on them. A
# row goes straight on through every regular vertex, and none is bent to reach a corner.
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import Line, point_tree, resampled, tangents
from .surface_grid import Grid
from .surface_topology import neighbour_lists, quad_vertex_normals

# How far from the line a vertex may be, in the quads around it, and how much the row runs the way
# of the line, as a cosine.
_REACH, _ALONG = 0.6, 0.85
_SMALLEST = 0.6
_STEP = 1 / 4
_SHORTEST, _FEWEST = 3.2, 4
# A row this far from the line on average counts for less than one on it.
_AWAY = 1.3
# The share of a row where another may follow the line already, and that has to be free of others.
_SHARED, _FREE = 0.3, 0.7


@dataclass(frozen=True)
class Row:
    line: int
    vertices: list[int]


@dataclass(frozen=True)
class _Found:
    worth: float
    row: Row
    # What of the line it runs along, as the first and last of its samples for each edge.
    spans: list[tuple[int, int]]


@dataclass(frozen=True)
class _Mesh:
    points: numpy.ndarray
    facing: numpy.ndarray
    neighbours: list[list[int]]
    # Past the end of an edge, from one vertex to the next, the one that follows straight on.
    onward: dict[tuple[int, int], int]
    quad: float
    # The mean side of the quads around each vertex.
    sides: numpy.ndarray


def rows_along(
    points: numpy.ndarray, quads: numpy.ndarray, lines: Sequence[Line], walls: BVHTree
) -> list[Row]:
    # Each row belongs to one line, the best match first, and hardly any vertex to two rows.
    mesh = mesh_of(points, quads)
    even = [resampled(line, _STEP * mesh.quad) for line in lines]
    found = [one for number, line in enumerate(even) for one in _beside(mesh, number, line, walls)]
    found.sort(key=lambda one: -one.worth)
    followed = [numpy.zeros(len(line.points), dtype=bool) for line in even]
    taken, rows = numpy.zeros(len(points), dtype=bool), []
    for one in found:
        line, free = one.row.line, ~taken[one.row.vertices]
        span = _covered(one.spans, even[line])
        if (span & followed[line]).sum() > _SHARED * span.sum() or free.mean() < _FREE:
            continue
        vertices = one.row.vertices if free.all() else _longest_free(one.row.vertices, free)
        if len(vertices) < _FEWEST:
            continue
        followed[line] |= span
        taken[vertices] = True
        rows.append(Row(line, vertices))
    return rows


def mesh_of(points: numpy.ndarray, quads: numpy.ndarray) -> _Mesh:
    grid = Grid.of(quads, len(points))
    lengths = numpy.linalg.norm(points[grid.pairs[:, 0]] - points[grid.pairs[:, 1]], axis=1)
    quad = float(numpy.median(lengths))
    total = numpy.bincount(grid.pairs.ravel(), numpy.repeat(lengths, 2), len(points))
    side = numpy.flatnonzero(grid.straight_on >= 0)
    ends = grid.end[side], grid.start[side], grid.end[grid.straight_on[side]]
    return _Mesh(
        points,
        quad_vertex_normals(points, quads),
        neighbour_lists(len(points), grid.pairs),
        {
            (before, here): after
            for here, before, after in zip(*(end.tolist() for end in ends), strict=True)
        },
        quad,
        numpy.maximum(total / numpy.maximum(grid.valence, 1), _SMALLEST * quad),
    )


def _beside(mesh: _Mesh, number: int, line: Line, walls: BVHTree) -> list[_Found]:
    ways, near = tangents(line), _near(mesh, line, walls)

    def follows(one: int, other: int) -> bool:
        if other not in near:
            return False
        edge = mesh.points[other] - mesh.points[one]
        least = _ALONG * float(numpy.linalg.norm(edge))
        return all(abs(float(edge @ ways[near[end][0]])) > least for end in (one, other))

    def after(before: int, here: int) -> int | None:
        if (before, here) in mesh.onward:
            ahead = mesh.onward[before, here]
            return ahead if follows(here, ahead) else None
        # Where the vertex is not regular, any edge that follows the line will do.
        came = mesh.points[here] - mesh.points[before]
        ahead = [
            other
            for other in mesh.neighbours[here]
            if other != before
            and follows(here, other)
            and (mesh.points[other] - mesh.points[here]) @ came > 0
        ]
        return min(ahead, key=lambda other: near[other][1], default=None)

    found, used = [], set()
    for one in near:
        for other in mesh.neighbours[one]:
            if (one, other) in used or not follows(one, other):
                continue
            row = _walked([one, other], after)
            pairs = list(pairwise(row))
            used.update(pairs, ((end, start) for start, end in pairs))
            steps = numpy.diff(mesh.points[row], axis=0)
            length = float(numpy.linalg.norm(steps, axis=1).sum())
            if length < _SHORTEST * mesh.quad or len(row) < _FEWEST:
                continue
            away = float(numpy.mean([near[vertex][1] for vertex in row]))
            spans = [(near[start][0], near[end][0]) for start, end in pairs]
            found.append(_Found(length * (_AWAY - away), Row(number, row), spans))
    return found


def _near(mesh: _Mesh, line: Line, walls: BVHTree) -> dict[int, tuple[int, float]]:
    # The vertices beside the line on the wall it is on: the nearest sample, and how far it is.
    points, reach = mesh.points, 2 * _REACH * mesh.quad
    low, high = line.points.min(axis=0) - reach, line.points.max(axis=0) + reach
    tree = point_tree(line.points)
    up = numpy.array([walls.find_nearest(place)[1] for place in line.points.tolist()])
    near = {}
    for vertex in numpy.flatnonzero(((points > low) & (points < high)).all(axis=1)).tolist():
        _, sample, distance = tree.find(points[vertex].tolist())
        away = distance / mesh.sides[vertex]
        if away < _REACH and up[sample] @ mesh.facing[vertex] > 0:
            near[vertex] = sample, away
    return near


def _walked(row: list[int], after: Callable[[int, int], int | None]) -> list[int]:
    # On from its last vertex, and then from its first, unless it comes back to where it started.
    for _ in range(2):
        seen = set(row)
        while (ahead := after(row[-2], row[-1])) is not None:
            if ahead == row[0] and len(row) > 3:
                return [*row, ahead]
            if ahead in seen:
                break
            row.append(ahead)
            seen.add(ahead)
        row.reverse()
    return row


def _covered(spans: list[tuple[int, int]], line: Line) -> numpy.ndarray:
    covered = numpy.zeros(len(line.points), dtype=bool)
    for start, end in spans:
        low, high = min(start, end), max(start, end)
        if line.closed and high - low >= len(covered) / 2:
            covered[high:] = covered[: low + 1] = True
        else:
            covered[low : high + 1] = True
    return covered


def _longest_free(vertices: list[int], free: numpy.ndarray) -> list[int]:
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], free.astype(int), [0]))))
    start, end = max(changes.reshape(-1, 2).tolist(), key=lambda run: run[1] - run[0])
    return vertices[start:end]
