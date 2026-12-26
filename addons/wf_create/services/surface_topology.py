# A surface as arrays: its triangles, the edges between them, normals, neighbours and parts.
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Self

import numpy
from mathutils.bvhtree import BVHTree


@dataclass(frozen=True)
class Edges:
    # Edges between two triangles, with the triangle on each side and the corner it starts from.
    pairs: numpy.ndarray
    left: numpy.ndarray
    right: numpy.ndarray
    left_corner: numpy.ndarray
    right_corner: numpy.ndarray
    # Edges with a triangle on one side only.
    border: numpy.ndarray
    border_face: numpy.ndarray
    border_corner: numpy.ndarray


def surface_edges(faces: numpy.ndarray) -> Edges:
    pairs = numpy.sort(half_edges(faces), axis=1)
    names = pairs[:, 0] * (pairs.max(initial=0) + 1) + pairs[:, 1]
    order = numpy.argsort(names, kind="stable")
    pairs = pairs[order]
    same = (pairs[1:] == pairs[:-1]).all(axis=1)
    # Among three or more faces on one edge there are no two sides: it is left out.
    around = numpy.concatenate(([False], same, [False]))
    first = numpy.flatnonzero(same & ~around[:-2] & ~around[2:])
    lonely = ~(around[:-1] | around[1:])[: len(pairs)]
    sides = faces.shape[1]
    left, right, alone = order[first], order[first + 1], order[lonely]
    return Edges(
        pairs[first],
        left // sides,
        right // sides,
        left % sides,
        right % sides,
        pairs[lonely],
        alone // sides,
        alone % sides,
    )


@dataclass(frozen=True)
class Surface:
    points: numpy.ndarray
    triangles: numpy.ndarray
    edges: Edges
    normals: numpy.ndarray
    areas: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self:
        edges = surface_edges(triangles)
        return cls(points, triangles, edges, *face_normals(points, triangles))

    def moved(self, points: numpy.ndarray) -> Self:
        normals = face_normals(points, self.triangles)
        return type(self)(points, self.triangles, self.edges, *normals)

    def middles(self) -> numpy.ndarray:
        return self.points[self.triangles].mean(axis=1)

    def tree(self) -> BVHTree:
        return triangle_tree(self.points, self.triangles)


def half_edges(triangles: numpy.ndarray) -> numpy.ndarray:
    return numpy.stack((triangles, numpy.roll(triangles, -1, axis=1)), axis=2).reshape(-1, 2)


def cross(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # numpy.cross spends most of its time on the axes it supports.
    (a, b, c), (d, e, f) = first.T, second.T
    return numpy.stack((b * f - c * e, c * d - a * f, a * e - b * d), axis=1)


def unit(vectors: numpy.ndarray) -> numpy.ndarray:
    return vectors / (numpy.linalg.norm(vectors, axis=1)[:, None] + 1e-20)


def triangle_tree(points: numpy.ndarray, triangles: numpy.ndarray) -> BVHTree:
    return BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)


def nearest_on(tree: BVHTree, place: list[float], near: float) -> tuple:
    # What find_nearest gives, in less than half the time when it is this `near`.
    hit = tree.find_nearest(place, near)
    return hit if hit[0] is not None else tree.find_nearest(place)


def face_normals(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    a, b, c = (points[triangles[:, corner]] for corner in range(3))
    normals = cross(b - a, c - a)
    double_area = numpy.linalg.norm(normals, axis=1)
    return normals / numpy.maximum(double_area, 1e-30)[:, None], double_area / 2


def vertex_sum(count: int, indices: numpy.ndarray, values: numpy.ndarray) -> numpy.ndarray:
    # The values that go to each vertex added up, one column at a time.
    columns = [numpy.bincount(indices, column, count) for column in values.T]
    return numpy.stack(columns, axis=1)


def neighbour_mean(values: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    count = len(values)
    first, second = pairs.T
    degree = numpy.bincount(first, minlength=count) + numpy.bincount(second, minlength=count)
    total = vertex_sum(count, first, values[second]) + vertex_sum(count, second, values[first])
    return numpy.where(degree[:, None] > 0, total / numpy.maximum(degree, 1)[:, None], values)


def neighbour_lists(count: int, pairs: numpy.ndarray) -> list[list[int]]:
    source = numpy.concatenate((pairs[:, 0], pairs[:, 1]))
    target = numpy.concatenate((pairs[:, 1], pairs[:, 0]))
    order = numpy.argsort(source, kind="stable")
    start = numpy.searchsorted(source[order], numpy.arange(count + 1)).tolist()
    target = target[order].tolist()
    return [target[start[vertex] : start[vertex + 1]] for vertex in range(count)]


def grown(chosen: numpy.ndarray, pairs: numpy.ndarray, rounds: int = 1) -> numpy.ndarray:
    chosen = chosen.copy()
    for _ in range(rounds):
        chosen[pairs[chosen[pairs].any(axis=1)]] = True
    return chosen


def connected_labels(count: int, first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # The smallest index reachable from each one.
    label = numpy.arange(count)
    while True:
        one, other = label[first], label[second]
        apart = one != other
        if not apart.any():
            return label
        numpy.minimum.at(label, numpy.maximum(one, other)[apart], numpy.minimum(one, other)[apart])
        while True:
            shorter = label[label]
            if (shorter == label).all():
                break
            label = shorter


def counted_edges(faces: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every edge once, and how many faces it has. One number for each edge sorts faster than two.
    first, second = half_edges(faces).T.astype(numpy.int64)
    count = int(faces.max()) + 1 if len(faces) else 1
    keys = numpy.minimum(first, second) * count + numpy.maximum(first, second)
    keys, uses = numpy.unique(keys, return_counts=True)
    return numpy.stack(numpy.divmod(keys, count), axis=1), uses


def quad_edges(quads: numpy.ndarray) -> numpy.ndarray:
    return counted_edges(quads)[0]


def quad_vertex_normals(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    normals = quad_across(points[quads])
    return unit(vertex_sum(len(points), quads.ravel(), numpy.repeat(normals, 4, axis=0)))


def corner_shape(corners: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The normal of each quad and the sine of its corners, below zero where one is folded.
    normals = unit(quad_across(corners))
    ahead = corners[:, [1, 2, 3, 0]] - corners
    length = numpy.sqrt(numpy.einsum("nij,nij->ni", ahead, ahead))
    turns = [cross(ahead[:, corner - 1], ahead[:, corner]) for corner in range(4)]
    turns = numpy.einsum("inj,nj->ni", numpy.stack(turns), normals)
    return normals, turns / numpy.maximum(length * length[:, [3, 0, 1, 2]], 1e-20)


def halves(quads: numpy.ndarray) -> numpy.ndarray:
    # The two triangles of every quad.
    return numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]]))


def quad_across(corners: numpy.ndarray) -> numpy.ndarray:
    # As long as two times its area.
    return cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])


def outline_of(quads: Iterable[Sequence[int]]) -> list[int] | None:
    # The vertices around a patch, or None when they are not one whole ring: quads that face the
    # other way, or more than two at an edge, leave none.
    pairs = [side for quad in quads for side in zip(quad, (*quad[1:], quad[0]), strict=True)]
    sides = set(pairs)
    rim = [(start, end) for start, end in sides if (end, start) not in sides]
    following = dict(rim)
    whole = len(sides) == len(pairs) and len(following) == len(rim)
    if not rim or not whole or set(following) != set(following.values()):
        return None
    outline = [min(following)]
    while (after := following[outline[-1]]) != outline[0]:
        outline.append(after)
    return outline if len(outline) == len(following) else None
