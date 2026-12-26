# Sews the quads the engine made for a part into the opening they were made for, vertex by vertex,
# and shares the room out between them and the rows beside them.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from .surface_coarse import coarsened
from .surface_fit import fit_quads, folded_vertices
from .surface_flow import nearest_facing
from .surface_gaps import border_loops
from .surface_mirror import Seam
from .surface_rim import monotonic, on_loop
from .surface_topology import grown, neighbour_mean, quad_edges, quad_vertex_normals, surface_edges

# Rounds that take the quads along with their border, and the share of the way they go in each.
_ALONG_ROUNDS, _ALONG = 8, 0.4
_RELAX_ROUNDS, _RELAX, _ROWS_BESIDE = 15, 0.5, 2
# The rows beside the new quads that may change with them.
_ROWS_SETTLED = 3


@dataclass(frozen=True)
class Sewn:
    # On the vertices of the mesh it goes into, and after them those of its own.
    points: numpy.ndarray
    quads: numpy.ndarray


def border_places(
    points: numpy.ndarray, corners: numpy.ndarray, triangles: numpy.ndarray, rims: list
) -> numpy.ndarray:
    # For every vertex of the traced part, where along its rim it goes and how many vertices the rim
    # has; no vertices away from the border. The corners of the layout go to a vertex of the rim.
    places = numpy.zeros((len(points), 2))
    loops = [numpy.array(loop)[::-1] for loop in border_loops(triangles)]
    for rim in rims:
        # The others are gaps the engine left.
        nearest = min(range(len(loops)), key=lambda index: _off(rim, points[loops[index]]))
        around = loops.pop(nearest)
        way = monotonic(points[around], rim)
        stops = numpy.flatnonzero(numpy.isin(around, corners))
        if len(stops):
            whole = _whole_places(way[stops], len(rim))
            twice = numpy.concatenate((way[stops], way[stops[:1]] + len(rim)))
            ahead = numpy.where(way < twice[0], way + len(rim), way)
            way = numpy.interp(ahead, twice, numpy.append(whole, whole[0] + len(rim)))
        places[around, 0], places[around, 1] = way % len(rim), len(rim)
    return places


def _off(rim: numpy.ndarray, loop: numpy.ndarray) -> float:
    return float(on_loop(rim, loop)[1].max())


def _whole_places(wanted: numpy.ndarray, count: int) -> numpy.ndarray:
    # The nearest whole places that leave one edge or more between them.
    places = numpy.round(wanted)
    for _ in range(count * len(places)):
        ahead = numpy.append(places[1:], places[0] + count)
        short = numpy.flatnonzero(ahead - places < 1)
        if not len(short) or len(places) > count:
            break
        first = short[0]
        following = (first + 1) % len(places)
        back = wanted[first] - places[first] < wanted[following] - places[following]
        places[first if back else following] += -1 if back else 1
    return places


def sewn(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    kept: numpy.ndarray,
    openings: Sequence[numpy.ndarray],
    walls: BVHTree,
) -> Sewn | None:
    # `kept` are the points of the mesh with the openings.
    # None when a border of the quads has not as many vertices as the opening it goes into.
    names, placed = numpy.full(len(points), -1), points.copy()
    loops = [numpy.array(loop)[::-1] for loop in border_loops(quads)]
    for opening in openings:
        fitting = [index for index, loop in enumerate(loops) if len(loop) == len(opening)]
        turns = [(_turn(points[loops[index]], kept[opening]), index) for index in fitting]
        if not turns:
            return None
        (_, turn), index = min(turns)
        # What else is open is a gap the engine left, to be filled later.
        around, there = loops.pop(index), numpy.roll(opening, turn)
        names[around], placed[around] = there, kept[there]
    inside = names < 0
    names[inside] = len(kept) + numpy.arange(inside.sum())
    placed = _taken_along(placed, quads, ~inside)

    def hold(moved: numpy.ndarray) -> numpy.ndarray:
        return numpy.where(inside[:, None], moved, placed)

    fitted = hold(fit_quads(placed, quads, walls, hold))
    return Sewn(fitted[inside], names[quads])


def _turn(places: numpy.ndarray, rim: numpy.ndarray) -> tuple[float, int]:
    # How far the vertices of the rim have to be turned to lie closest to the places.
    turns = range(len(rim))
    away = [float(((numpy.roll(rim, turn, axis=0) - places) ** 2).sum()) for turn in turns]
    best = int(numpy.argmin(away))
    return away[best], best


def _taken_along(
    points: numpy.ndarray, quads: numpy.ndarray, fixed: numpy.ndarray
) -> numpy.ndarray:
    pairs = quad_edges(quads)
    for _ in range(_ALONG_ROUNDS):
        shift = _ALONG * (neighbour_mean(points, pairs) - points)
        points = numpy.where(fixed[:, None], points, points + shift)
    return points


def flaws(points: numpy.ndarray, quads: numpy.ndarray) -> int:
    # The vertices inside without four edges and those that fold. A side that is open counts too: a
    # grid of its own will fill a gap the engine left.
    pairs, border = quad_edges(quads), surface_edges(quads).border
    edges = numpy.bincount(pairs.ravel(), minlength=len(points))
    edges[border] = 4
    irregular = (edges != 4) & (edges > 0)
    return int((irregular | folded_vertices(points, quads)).sum()) + len(border)


def thinned_out(
    points: numpy.ndarray, quads: numpy.ndarray, first: int, target_quads: int, walls: BVHTree
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The quads with a vertex from `first` on and the rows beside them become as few as the rest of
    # the mesh leaves room for, and as regular as the shape allows. The others stay as they are.
    near = grown(numpy.arange(len(points)) >= first, quad_edges(quads), _ROWS_SETTLED)
    chosen = near[quads].any(axis=1)
    rest, part = quads[~chosen], quads[chosen]
    # The vertices that both have come first, and keep their places and numbers.
    shared = numpy.intersect1d(rest, part)
    used = numpy.concatenate((shared, numpy.setdiff1d(part, shared)))
    names = numpy.zeros(len(points), dtype=numpy.int64)
    names[used] = numpy.arange(len(used))
    placed, part, _ = coarsened(
        points[used],
        names[part],
        max(1, target_quads - len(rest)),
        Seam([], numpy.zeros((len(used), 0), dtype=bool)),
        surface=walls,
        held=numpy.arange(len(used)) < len(shared),
    )
    added = placed[len(shared) :]
    names = numpy.concatenate((shared, len(points) + numpy.arange(len(added))))
    points, quads = numpy.concatenate((points, added)), numpy.concatenate((rest, names[part]))
    used, quads = numpy.unique(quads, return_inverse=True)
    return points[used], quads.reshape(-1, 4)


def relaxed(
    points: numpy.ndarray, quads: numpy.ndarray, first: int, walls: BVHTree, quad: float
) -> numpy.ndarray:
    # The vertices from `first` on and the rows beside them, along the surface.
    pairs = quad_edges(quads)
    moving = grown(numpy.arange(len(points)) >= first, pairs, _ROWS_BESIDE)
    moving[surface_edges(quads).border] = False
    for _ in range(_RELAX_ROUNDS):
        facing = quad_vertex_normals(points, quads)
        shift = neighbour_mean(points, pairs) - points
        shift -= (shift * facing).sum(axis=1)[:, None] * facing
        moved = points.copy()
        moved[moving] += _RELAX * shift[moving]
        moved[moving] = [
            nearest_facing(walls, place, ahead, quad)[0]
            for place, ahead in zip(moved[moving].tolist(), facing[moving].tolist(), strict=True)
        ]
        folds = folded_vertices(moved, quads) & ~folded_vertices(points, quads)
        points = numpy.where(grown(folds, pairs)[:, None], points, moved)
    return points
