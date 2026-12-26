# The last word on where every vertex goes: rows run straight on, quads are square and as wide as
# those around them, and only beside a strong corner do they come closer, step by step.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import Line
from .surface_align import laid_beside, planned_ways
from .surface_cover import covering
from .surface_grid import Grid, side_of_quads
from .surface_settle import kept_apart, seats_of, unspoiled
from .surface_springs import settled_springs
from .surface_squares import along_edges, edge_vertices
from .surface_support import Supported, widths
from .surface_topology import Surface, quad_vertex_normals, unit, vertex_sum

# How much each wish counts for the way of an edge: to make its quads square, to go on from the
# edges before and after, to follow the plan of the flow and to stay as it is.
_SQUARE, _STRAIGHT, _PLANNED, _SAME = 1.5, 1.0, 0.5, 0.3
# An edge is as long as the ones across its quads, and this much as long as those before and after.
_BEFORE, _EVEN = 0.35, 0.5
# How hard a vertex holds on to its place, to its corner, and one that has to stay.
_ANCHOR, _SEAT, _FIRM = 0.03, 4.0, 1e3
_STEP = 0.7
# In quads: two corners this close still get a row each, and how close two such rows may come.
_ROOM, _CLOSEST = 0.12, 0.1


@dataclass(frozen=True)
class Ground:
    # What the quads lie on: the surface the flow was planned for with the way they run on each of
    # its triangles, the walls they go back to, the points they have to cover and the corners.
    surface: Surface
    directions: numpy.ndarray
    walls: BVHTree
    skin: numpy.ndarray
    corners: Sequence[Line]


def relaxed(
    mesh: Supported, ground: Ground, kept: numpy.ndarray, rounds: int, passes: int = 1
) -> numpy.ndarray:
    # What would leave the surface bare goes back, and the rest is made again around it.
    points = mesh.points
    for _ in range(passes):
        eased = _Eased(points, mesh, ground, kept).after(rounds)
        points = covering(mesh.points, eased, mesh.quads, ground.skin)
        bare = (points != eased).any(axis=1)
        if not bare.any():
            break
        kept = kept | bare
    return points


class _Eased:
    def __init__(
        self, points: numpy.ndarray, mesh: Supported, ground: Ground, kept: numpy.ndarray
    ) -> None:
        self._started, self._quads, self._ground = points, mesh.quads, ground
        self._hold = mesh.seam.hold
        self._grid = grid = Grid.of(mesh.quads, len(points))
        self._quad = side_of_quads(points, grid)
        self._kept = kept | (grid.border & ~mesh.seam.on.any(axis=1))
        self._seats = {
            vertex: line
            for vertex, line in seats_of(points, grid, ground.corners, mesh.rows, _ROOM).items()
            if not self._kept[vertex]
        }
        self._wide = self._between(points, widths(points, mesh, grid))
        self._link()
        _, sliding, beside = edge_vertices(points, mesh.quads)
        loose = ~self._kept[sliding] & ~numpy.isin(sliding, list(self._seats))
        self._sliding, self._beside = sliding[loose], beside[loose]
        self._tree = ground.surface.tree()

    def after(self, rounds: int) -> numpy.ndarray:
        points = self._started
        for _ in range(rounds):
            points = self._moved(points)
        return kept_apart(self._started, points, self._quads, self._grid.pairs)

    def _link(self) -> None:
        # Which edges are across a quad from each other and which follow one another.
        grid, count = self._grid, len(self._grid.pairs)
        self._side = side = grid.edge.ravel()
        # Whether the side of the quad runs the way of its edge.
        self._along = numpy.where(grid.pairs[side, 0] == grid.start, 1.0, -1.0)
        here = numpy.flatnonzero(grid.straight_on >= 0)
        ahead = grid.straight_on[here]
        self._to = numpy.concatenate((side[here], side[ahead]))
        self._from = numpy.concatenate((side[ahead], side[here]))
        self._turn = numpy.tile(self._along[here] * self._along[ahead], 2)
        opposite = numpy.roll(grid.edge, 2, axis=1).ravel()
        self._links = numpy.concatenate((side, self._to))
        self._others = numpy.concatenate((opposite, self._from))
        self._share = numpy.where(numpy.arange(len(self._links)) < len(side), 1.0, _BEFORE)
        self._total = numpy.maximum(numpy.bincount(self._links, self._share, count), 1e-9)

    def _between(self, points: numpy.ndarray, wide: numpy.ndarray) -> numpy.ndarray:
        # Two rows on two corners are as far apart as the corners.
        for at, ends in enumerate(self._grid.pairs.tolist()):
            lines = [self._seats.get(vertex) for vertex in ends]
            if None in lines or lines[0] is lines[1]:
                continue
            one, other = (
                numpy.array(line.find(points[vertex].tolist())[0])
                for vertex, line in zip(ends, lines, strict=True)
            )
            apart = float(numpy.linalg.norm(one - other)) / self._quad
            wide[at] = min(wide[at], max(apart, _CLOSEST))
        return wide

    def _moved(self, points: numpy.ndarray) -> numpy.ndarray:
        facing = quad_vertex_normals(points, self._quads)
        first, second = self._grid.pairs.T
        edges = points[second] - points[first]
        size = numpy.maximum(numpy.linalg.norm(edges, axis=1), 1e-12)
        length = self._lengths(size)
        ways = self._ways(points, edges / size[:, None], unit(facing[first] + facing[second]))
        weight = numpy.median(size) / length
        moved = settled_springs(
            points,
            self._grid.pairs,
            ways * length[:, None],
            weight=weight,
            **self._anchors(points, max(1.0, float(numpy.median(weight)))),
        )
        moved = points + _STEP * (moved - points)
        ways_out = points[self._beside] - points[self._sliding, None]
        shift = (moved - points)[self._sliding]
        moved[self._sliding] = points[self._sliding] + along_edges(shift, ways_out)
        found = laid_beside(self._ground.walls, moved, facing, 0.0, self._quad)
        found = numpy.where(self._kept[:, None] | numpy.isnan(found), points, found)
        return unspoiled(points, self._hold(found), self._quads)

    def _lengths(self, size: numpy.ndarray) -> numpy.ndarray:
        # Evened out against how wide the rows should be.
        free = numpy.log(size / self._wide)
        around = numpy.bincount(self._links, self._share * free[self._others], len(size))
        return numpy.exp((1 - _EVEN) * free + _EVEN * around / self._total) * self._wide

    def _ways(self, points: numpy.ndarray, ways: numpy.ndarray, up: numpy.ndarray) -> numpy.ndarray:
        count, ground = len(ways), self._ground
        square = vertex_sum(count, self._side, self._along[:, None] * _squares(points[self._quads]))
        # The edges before and after, laid on the surface here.
        come = self._turn[:, None] * ways[self._from]
        here = up[self._to]
        come = unit(come - (come * here).sum(axis=1)[:, None] * here)
        rise = (ways * up).sum(axis=1)[self._to]
        come = come * numpy.sqrt(numpy.maximum(1 - rise**2, 0))[:, None] + rise[:, None] * here
        middles = points[self._grid.pairs].mean(axis=1)
        planned, clear = planned_ways(
            self._tree, ground.surface, ground.directions, middles, ways, up, self._quad
        )
        return unit(
            _SQUARE * square
            + _STRAIGHT * vertex_sum(count, self._to, come)
            + _PLANNED * planned * clear[:, None]
            + _SAME * ways
        )

    def _anchors(self, points: numpy.ndarray, much: float) -> dict[str, numpy.ndarray]:
        goal, anchor = points.copy(), numpy.where(self._kept, _FIRM, _ANCHOR)
        for vertex, line in self._seats.items():
            goal[vertex] = line.find(points[vertex].tolist())[0]
        anchor[list(self._seats)] = _SEAT * much
        return {"goal": goal, "anchor": anchor}


def _squares(corners: numpy.ndarray) -> numpy.ndarray:
    # The way each side of each quad would run if it were a square.
    a, b, c, d = corners.transpose(1, 0, 2)
    one, other = unit(b + c - a - d), unit(c + d - a - b)
    between, beside = unit(one + other), unit(one - other)
    one, other = (between + beside) / 2**0.5, (between - beside) / 2**0.5
    return numpy.stack((one, other, -one, -other), axis=1).reshape(-1, 3)
