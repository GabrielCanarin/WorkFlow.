# Makes the corners of the quads as square as their neighbours allow. Every quad pulls its vertices
# to the rectangle closest to it, so it keeps its size and proportions.
from collections.abc import Callable

import numpy

from .surface_topology import cross, half_edges, surface_edges, unit, vertex_sum

_ROUNDS, _STEP = 30, 0.5
# Vertices of an edge that turns more than this (cosine) stay on it.
_EDGE_TURN = 0.85
# An edge that turns more than this (cosine between its two ways out) has a corner there.
_CORNER = -0.7
# How far along its edge a vertex goes in one round, so that it never passes the next one.
_SLIDE = 0.4


def squared_up(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    lay: Callable[[numpy.ndarray], numpy.ndarray],
) -> numpy.ndarray:
    # `lay` puts the moved vertices back on the surface.
    count = len(points)
    shared = numpy.maximum(numpy.bincount(quads.ravel(), minlength=count), 1)[:, None]
    held, sliding, beside = edge_vertices(points, quads)
    ends = half_edges(quads)
    ends = numpy.concatenate((ends, ends[:, ::-1]))
    ends = ends[numpy.isin(ends[:, 0], sliding)]
    for _ in range(_ROUNDS):
        rectangles = _rectangles(points[quads]).reshape(-1, 3)
        shift = _STEP * (vertex_sum(count, quads.ravel(), rectangles) / shared - points)
        pulled = _to_the_closest(points, ends)
        shift[sliding] = along_edges(pulled[sliding], points[beside] - points[sliding, None])
        shift[held] = 0
        points = lay(points + shift)
    return points


def _to_the_closest(points: numpy.ndarray, ends: numpy.ndarray) -> numpy.ndarray:
    # Towards what is around a vertex, and most of all what is close: between two lines that run
    # side by side, that makes the short sides of the quads go straight across.
    ways = points[ends[:, 1]] - points[ends[:, 0]]
    pull = 1 / (numpy.linalg.norm(ways, axis=1) + 1e-12)
    total = vertex_sum(len(points), ends[:, 0], ways * pull[:, None])
    weight = numpy.bincount(ends[:, 0], pull, len(points))
    return total / numpy.maximum(weight, 1e-30)[:, None]


def edge_vertices(
    points: numpy.ndarray, quads: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # The vertices where edges meet, end or turn, which stay, and those along one, with the two
    # beside them. A border is an edge too.
    corners = points[quads]
    normals = unit(cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
    edges = surface_edges(quads)
    turned = (normals[edges.left] * normals[edges.right]).sum(axis=1) < _EDGE_TURN
    pairs = numpy.concatenate((edges.pairs[turned], edges.border))
    pairs = numpy.concatenate((pairs, pairs[:, ::-1]))
    pairs = pairs[numpy.argsort(pairs[:, 0], kind="stable")]
    vertices, first, met = numpy.unique(pairs[:, 0], return_index=True, return_counts=True)
    along = first[met == 2]
    beside = numpy.stack((pairs[along, 1], pairs[along + 1, 1]), axis=1)
    sliding = vertices[met == 2]
    one, other = (unit(points[beside[:, way]] - points[sliding]) for way in range(2))
    straight = (one * other).sum(axis=1) < _CORNER
    held = numpy.concatenate((vertices[met != 2], sliding[~straight]))
    return held, sliding[straight], beside[straight]


def along_edges(shift: numpy.ndarray, ways: numpy.ndarray) -> numpy.ndarray:
    # The part of each shift that follows one of the two ways its vertex can go.
    share = (shift[:, None] * ways).sum(axis=2) / ((ways * ways).sum(axis=2) + 1e-30)
    slid = numpy.clip(share, 0, _SLIDE)[:, :, None] * ways
    missed = numpy.linalg.norm(slid - shift[:, None], axis=2)
    return slid[numpy.arange(len(shift)), missed.argmin(axis=1)]


def _rectangles(corners: numpy.ndarray) -> numpy.ndarray:
    a, b, c, d = corners.transpose(1, 0, 2)
    middle = (a + b + c + d) / 4
    ahead, aside = (b + c - a - d) / 4, (c + d - a - b) / 4
    # The two square directions that turn the least from the ones the quad has.
    one, other = unit(ahead), unit(aside)
    between, across = unit(one + other), unit(one - other)
    ahead = (between + across) * numpy.linalg.norm(ahead, axis=1)[:, None] / numpy.sqrt(2)
    aside = (between - across) * numpy.linalg.norm(aside, axis=1)[:, None] / numpy.sqrt(2)
    return numpy.stack(
        (
            middle - ahead - aside,
            middle + ahead - aside,
            middle + ahead + aside,
            middle - ahead + aside,
        ),
        axis=1,
    )
