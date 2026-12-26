# Cuts a surface at its mirror planes, keeps the seam on them while the quads are laid, and joins
# the reflections into one mesh.
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ..core.mirror import AXES, Plane

# Vertices this close to a plane are on it, on a mesh one unit large: a cut beside them would only
# leave slivers.
_ON_PLANE = 1e-4
# The same for the vertices that were laid on it.
_SAME_PLACE = 1e-9
# How far from the plane, in edges, the engine may leave the border of the part.
_SEAM_REACH = 0.3


def cut(
    points: numpy.ndarray, triangles: numpy.ndarray, planes: Sequence[Plane]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    for plane in planes:
        points, triangles = _cut(points, triangles, plane)
        if not len(triangles):
            raise ValueError(f"The mesh has nothing on the side of {AXES[plane.axis]} to mirror.")
    return points, triangles


def _cut(
    points: numpy.ndarray, triangles: numpy.ndarray, plane: Plane
) -> tuple[numpy.ndarray, numpy.ndarray]:
    above = _above(points, plane)
    above[numpy.abs(above) < _ON_PLANE] = 0
    points = points.copy()
    points[above == 0, plane.axis] = plane.place

    side = numpy.sign(above)[triangles]
    inside = (side >= 0).all(axis=1) & (side > 0).any(axis=1)
    crossing = (side > 0).any(axis=1) & (side < 0).any(axis=1)
    # Each corner is followed by the place where the plane cuts the edge that leaves it, if it does.
    corners = triangles[crossing]
    following = numpy.roll(corners, -1, axis=1)
    cuts = above[corners] * above[following] < 0
    pairs = numpy.sort(numpy.stack((corners[cuts], following[cuts]), axis=1), axis=1)
    pairs, place = numpy.unique(pairs, axis=0, return_inverse=True)
    share = above[pairs[:, 0]] / (above[pairs[:, 0]] - above[pairs[:, 1]])
    added = points[pairs[:, 0]] + share[:, None] * (points[pairs[:, 1]] - points[pairs[:, 0]])
    added[:, plane.axis] = plane.place

    outline = numpy.full((len(corners), 6), -1)
    outline[:, ::2] = numpy.where(above[corners] >= 0, corners, -1)
    outline[:, 1::2][cuts] = len(points) + place.reshape(-1)
    # What is left of a triangle has three or four corners, in their order.
    order = numpy.argsort(outline < 0, axis=1, kind="stable")[:, :4]
    left = numpy.take_along_axis(outline, order, axis=1)
    four = left[:, 3] >= 0
    faces = numpy.concatenate((triangles[inside], left[:, :3], left[four][:, [0, 2, 3]]))
    used, renamed = numpy.unique(faces, return_inverse=True)
    return numpy.concatenate((points, added))[used], renamed.reshape(-1, 3)


def _above(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    return plane.side * (points[:, plane.axis] - plane.place)


@dataclass(frozen=True)
class Seam:
    # The vertices of the part that belong to the plane, one column for each plane.
    planes: Sequence[Plane]
    on: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, faces: numpy.ndarray, planes: Sequence[Plane]) -> Self:
        ends = numpy.stack((faces, numpy.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
        pairs, uses = numpy.unique(numpy.sort(ends, axis=1), axis=0, return_counts=True)
        length = numpy.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
        reach = _SEAM_REACH * float(numpy.median(length))
        border = pairs[uses == 1]
        on = numpy.zeros((len(points), len(planes)), dtype=bool)
        away = [numpy.abs(_above(points, plane))[border].max(axis=1) for plane in planes]
        for column, distance in enumerate(away):
            # Where two planes meet, a short edge is close to both and lies on one.
            closest = distance <= numpy.min(away, axis=0)
            on[border[(distance < reach) & closest], column] = True
        return cls(planes, on)

    def reaching(self, count: int) -> Self:
        # With vertices added after the others, all of them away from the planes.
        added = numpy.zeros((count - len(self.on), len(self.planes)), dtype=bool)
        return type(self)(self.planes, numpy.concatenate((self.on, added)))

    def hold(self, points: numpy.ndarray) -> numpy.ndarray:
        held = points.copy()
        for column, plane in enumerate(self.planes):
            beyond = self.on[:, column] | (_above(points, plane) < 0)
            held[beyond, plane.axis] = plane.place
        return held


def one_side(
    points: numpy.ndarray, faces: numpy.ndarray, planes: Sequence[Plane]
) -> tuple[tuple[numpy.ndarray, numpy.ndarray], Sequence[Plane]]:
    # What `joined` started from, or the whole mesh and no planes when faces go across them.
    kept = numpy.ones(len(faces), dtype=bool)
    for plane in planes:
        above = _above(points, plane)[faces]
        inside = (above > -_SAME_PLACE).all(axis=1)
        if not (inside | (above < _SAME_PLACE).all(axis=1)).all():
            return (points, faces), ()
        kept &= inside
    used, renamed = numpy.unique(faces[kept], return_inverse=True)
    return (points[used], renamed.reshape(-1, faces.shape[1])), planes


def joined(
    points: numpy.ndarray, faces: numpy.ndarray, seam: Seam
) -> tuple[numpy.ndarray, numpy.ndarray]:
    on = seam.on
    for column, plane in enumerate(seam.planes):
        # A face with no corner off the plane would only be there twice.
        faces = faces[~on[faces, column].all(axis=1)]
        apart = ~on[:, column]
        reflected = points[apart]
        reflected[:, plane.axis] = 2 * plane.place - reflected[:, plane.axis]
        twin = numpy.arange(len(points))
        twin[apart] = len(points) + numpy.arange(len(reflected))
        points = numpy.concatenate((points, reflected))
        # Turned over from the same first corner, so a quad is split along the same diagonal.
        faces = numpy.concatenate((faces, numpy.roll(twin[faces][:, ::-1], 1, axis=1)))
        on = numpy.concatenate((on, on[apart]))
    return points, faces
