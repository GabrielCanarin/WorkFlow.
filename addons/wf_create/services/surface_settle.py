# The last touch on the quads, which adds none and takes none out: the rows that run along a strong
# corner sit on it, the ones beside them come closer, and all the others go straight and evenly from
# one to the next.
from collections.abc import Sequence

import numpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, samples
from .surface_fit import Hold, folded_vertices, on_surface, unfolded
from .surface_flow import row_edges
from .surface_grid import Grid, side_of_quads
from .surface_matched import Row, rows_along
from .surface_squares import along_edges, edge_vertices
from .surface_topology import (
    corner_shape,
    grown,
    halves,
    neighbour_mean,
    quad_vertex_normals,
    triangle_tree,
)

_ROUNDS = 60
# The rows reach their corners in this many rounds, so that the others have time to make room.
_ARRIVE = 15
_STRAIGHT, _EVEN, _AROUND = 0.5, 0.15, 0.3
# In quads: two corners closer than this have no room for a row each, and how closely their samples
# lie.
_ROOM, _STEP = 0.4, 1 / 8
# In quads: how far from the end of its corner a vertex does not belong on it any more.
_PAST = 0.35
# How closely the drawn lines are sampled, and up to how many rows away the others bend with them.
_ROW_STEP, _BEND_WITH = 0.5, 3
# The sine of the sharpest corner a move may leave, how much sharper it may make one that was sharp
# already, and how far a quad may turn.
_SHARPEST, _SHARPER, _TURN = 0.3, 0.98, 0.3
_NOTHING = 1e-4
_BACK_ROUNDS, _UNSPOIL_ROUNDS = 5, 25


def settled(  # noqa: PLR0913, PLR0917 - the quads, the corners and what holds them
    points: numpy.ndarray,
    quads: numpy.ndarray,
    corners: Sequence[Line],
    walls: BVHTree,
    hold: Hold,
    drawn: Sequence[Line] = (),
) -> numpy.ndarray:
    # The rows along what the user drew stay where they are.
    points = started = unfolded(points, quads, walls, hold)
    grid = Grid.of(quads, len(points))
    quad = side_of_quads(points, grid)
    kept = numpy.zeros(len(points), dtype=bool)
    kept[row_edges(points, quads, *samples(drawn, _ROW_STEP * quad))] = True
    seats = seats_of(points, grid, corners, rows_along(points, quads, corners, walls), _ROOM)
    seats = {vertex: line for vertex, line in seats.items() if not kept[vertex]}
    seated = numpy.zeros(len(points), dtype=bool)
    seated[list(seats)] = True
    straightened = _Straightened(points, grid, seated, kept)
    for number in range(_ROUNDS):
        moved = points + straightened.shift(points)
        moved = on_surface(moved, straightened.free, quads, walls, quad)
        share = min(1, (number + 1) / _ARRIVE)
        for vertex, line in seats.items():
            seat = numpy.array(line.find(moved[vertex].tolist())[0])
            moved[vertex] = points[vertex] + share * (seat - points[vertex])
        points = unspoiled(points, hold(moved), quads)
    return kept_apart(started, points, quads, grid.pairs)


def seats_of(
    points: numpy.ndarray, grid: Grid, corners: Sequence[Line], rows: Sequence[Row], room: float
) -> dict[int, KDTree]:
    # The line each vertex of a matched row goes to. Where two lines are closer than `room` quads,
    # the row that matched worse stays free.
    quad = side_of_quads(points, grid)
    trees = [point_tree(resampled(line, _STEP * quad).points) for line in corners]
    rank = {
        vertex: (number, trees[row.line])
        for number, row in enumerate(rows)
        for vertex in row.vertices
    }
    places = {
        vertex: numpy.array(line.find(points[vertex].tolist())[0])
        for vertex, (_, line) in rank.items()
    }
    tips = [line.points[end] for line in corners if not line.closed for end in (0, -1)]
    ends = numpy.array(tips).reshape(-1, 3)
    past = {
        vertex
        for vertex, place in places.items()
        if numpy.linalg.norm(points[vertex] - place) > _PAST * quad
        and (numpy.linalg.norm(ends - place, axis=1) < _STEP * quad).any()
    }
    crowded = {
        max(pair, key=lambda vertex: rank[vertex][0])
        for pair in grid.pairs.tolist()
        if all(vertex in rank for vertex in pair)
        and rank[pair[0]][0] != rank[pair[1]][0]
        and numpy.linalg.norm(places[pair[0]] - places[pair[1]]) < room * quad
    }
    return {vertex: line for vertex, (_, line) in rank.items() if vertex not in crowded | past}


class _Straightened:
    def __init__(
        self,
        points: numpy.ndarray,
        grid: Grid,
        seated: numpy.ndarray,
        kept: numpy.ndarray,
    ) -> None:
        self._grid = grid
        side = numpy.flatnonzero(grid.straight_on >= 0)
        before, after = grid.start[side], grid.end[grid.straight_on[side]]
        once = before < after
        # Each regular vertex twice, between the two pairs of vertices opposite each other.
        self._middle = grid.end[side][once]
        self._before, self._after = before[once], after[once]
        self.free = ~seated & ~grid.border
        # The row on each side of what the user drew bends with it.
        away = _rows_away(kept, grid.pairs)
        self._loose = numpy.clip((away - 1) / (_BEND_WITH - 1), 0, 1)[:, None]
        self._irregular = self.free.copy()
        self._irregular[self._middle] = False
        held, sliding, beside = edge_vertices(points, grid.quads)
        self._held = held[~seated[held]]
        self._sliding, self._beside = sliding[~seated[sliding]], beside[~seated[sliding]]

    def shift(self, points: numpy.ndarray) -> numpy.ndarray:
        shift = numpy.zeros_like(points)
        here, before, after = (points[at] for at in (self._middle, self._before, self._after))
        across = after - before
        length = (across * across).sum(axis=1) + 1e-20
        share = numpy.clip(((here - before) * across).sum(axis=1) / length, 0, 1)
        uneven = (((before + after) / 2 - here) * across).sum(axis=1) / length
        numpy.add.at(
            shift,
            self._middle,
            _STRAIGHT * (before + share[:, None] * across - here)
            + _EVEN * uneven[:, None] * across,
        )
        around = neighbour_mean(points, self._grid.pairs) - points
        shift[self._irregular] = _AROUND * around[self._irregular]
        shift[self._grid.border] = 0
        # The edges of the shape that no row was matched to stay where they are.
        shift[self._held] = 0
        shift *= self._loose
        ways = points[self._beside] - points[self._sliding, None]
        shift[self._sliding] = along_edges(shift[self._sliding], ways)
        facing = quad_vertex_normals(points, self._grid.quads)
        return shift - (shift * facing).sum(axis=1)[:, None] * facing


def _rows_away(kept: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    away, reached = numpy.full(len(kept), _BEND_WITH), kept
    for number in range(_BEND_WITH):
        away[reached] = numpy.minimum(away[reached], number)
        reached = grown(reached, pairs)
    return away


def unspoiled(before: numpy.ndarray, moved: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # Nobody goes where a quad would be spoiled.
    normals, sines = corner_shape(before[quads])
    allowed = numpy.minimum(_SHARPEST, _SHARPER * sines.min(axis=1) - _NOTHING)
    back = numpy.zeros(len(before), dtype=bool)
    for _ in range(_UNSPOIL_ROUNDS):
        turned, sharp = corner_shape(moved[quads])
        spoiled = (sharp.min(axis=1) < allowed) | ((turned * normals).sum(axis=1) < _TURN)
        spoiled &= ~back[quads].all(axis=1)
        if not spoiled.any():
            break
        back[quads[spoiled]] = True
        moved = numpy.where(back[:, None], before, moved)
    return moved


def kept_apart(
    before: numpy.ndarray, moved: numpy.ndarray, quads: numpy.ndarray, pairs: numpy.ndarray
) -> numpy.ndarray:
    # Between two thin walls the quads may have gone through each other. There all goes back to how
    # it was, a wider patch each time.
    were = tangled(before, quads)
    for rings in range(1, _BACK_ROUNDS + 1):
        spoiled = tangled(moved, quads) & ~were
        if not spoiled.any():
            return moved
        for _ in range(rings):
            spoiled = grown(spoiled, pairs)
        moved = numpy.where(spoiled[:, None], before, moved)
    return before


def tangled(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    triangles = halves(quads)
    tree = triangle_tree(points, triangles)
    crossing = [
        index
        for pair in tree.overlap(tree)
        if not {*triangles[pair[0]].tolist()} & {*triangles[pair[1]].tolist()}
        for index in pair
    ]
    found = folded_vertices(points, quads)
    found[triangles[crossing]] = True
    return found
