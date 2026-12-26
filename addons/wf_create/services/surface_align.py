# Turns the rows of quads the way the flow was planned. The engine and the thinning keep which quad
# is beside which, but leave the rows slanted and wavy.
import numpy
from mathutils.bvhtree import BVHTree

from .surface_fit import Hold
from .surface_grid import Grid, side_of_quads
from .surface_settle import kept_apart, unspoiled
from .surface_springs import settled_springs
from .surface_topology import Surface, nearest_on, quad_vertex_normals, unit

# How hard a vertex holds on to its place, and one that has to stay.
_ANCHOR, _FIRM = 0.02, 1e3
# The sides across a quad from each other become this much more alike each time.
_EVEN, _EVEN_ROUNDS = 0.3, 3
# How far towards the new place a vertex goes at once.
_STEP = 0.8
# As cosines: a wall that faces another way is not the one the quads lie on, and a plan that stands
# up from the surface says nothing.
_SAME_WALL, _FLAT = 0.3, 0.3
# In quads: most vertices are this close to the surface already.
_CLOSE_BY = 0.25


def aligned(  # noqa: PLR0913, PLR0917 - the quads, the plan and what holds them
    points: numpy.ndarray,
    quads: numpy.ndarray,
    surface: Surface,
    directions: numpy.ndarray,
    hold: Hold,
    fixed: numpy.ndarray,
    rounds: int,
) -> numpy.ndarray:
    # `directions` is the way the quads run on each triangle of the surface.
    walls, grid, started = surface.tree(), Grid.of(quads, len(points)), points
    anchor = numpy.where(fixed, _FIRM, _ANCHOR)
    first, second = grid.pairs.T
    quad = side_of_quads(points, grid)
    for _ in range(rounds):
        facing = quad_vertex_normals(points, quads)
        edges, up = points[second] - points[first], unit(facing[first] + facing[second])
        middles = (points[first] + points[second]) / 2
        planned, strength = planned_ways(walls, surface, directions, middles, edges, up, quad)
        rise = (edges * up).sum(axis=1)
        flat = numpy.linalg.norm(edges - rise[:, None] * up, axis=1)
        wanted = planned * _alike(grid, flat)[:, None] + rise[:, None] * up
        wanted = numpy.where(strength[:, None], wanted, edges)
        moved = settled_springs(points, grid.pairs, wanted, goal=points, anchor=anchor, enough=1e-4)
        found = laid_beside(walls, points + _STEP * (moved - points), facing, _SAME_WALL, quad)
        found = numpy.where(fixed[:, None] | numpy.isnan(found), points, found)
        points = unspoiled(points, hold(found), quads)
    return kept_apart(started, points, quads, grid.pairs)


def planned_ways(  # noqa: PLR0913, PLR0917 - the plan and the edges
    walls: BVHTree,
    surface: Surface,
    directions: numpy.ndarray,
    middles: numpy.ndarray,
    edges: numpy.ndarray,
    up: numpy.ndarray,
    quad: float,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Of the four ways the quads run at the middle of each edge, the closest to it, and whether the
    # plan says anything there.
    face = numpy.array(
        [nearest_on(walls, place, _CLOSE_BY * quad)[2] for place in middles.tolist()]
    )
    along = directions[face] - (directions[face] * up).sum(axis=1)[:, None] * up
    clear = numpy.linalg.norm(along, axis=1) > _FLAT
    along = unit(along)
    across = numpy.cross(up, along)
    one, other = (edges * along).sum(axis=1), (edges * across).sum(axis=1)
    ways = numpy.where(
        (numpy.abs(one) > numpy.abs(other))[:, None],
        numpy.sign(one)[:, None] * along,
        numpy.sign(other)[:, None] * across,
    )
    return ways, clear & ((surface.normals[face] * up).sum(axis=1) > _SAME_WALL)


def laid_beside(
    walls: BVHTree, places: numpy.ndarray, facing: numpy.ndarray, least: float, quad: float
) -> numpy.ndarray:
    # The nearest place of the surface to each one, or nothing where it faces another way.
    hits = [nearest_on(walls, place, _CLOSE_BY * quad)[:2] for place in places.tolist()]
    found, normals = numpy.array(hits).reshape(-1, 2, 3).transpose(1, 0, 2)
    away = (normals * facing).sum(axis=1) <= least
    return numpy.where(away[:, None], numpy.nan, found)


def _alike(grid: Grid, lengths: numpy.ndarray) -> numpy.ndarray:
    opposite = numpy.roll(grid.edge, 2, axis=1).ravel()
    for _ in range(_EVEN_ROUNDS):
        facing = numpy.bincount(grid.edge.ravel(), lengths[opposite], len(lengths)) / grid.uses
        lengths = (1 - _EVEN) * lengths + _EVEN * facing
    return lengths
