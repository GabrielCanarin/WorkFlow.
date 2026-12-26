# Flat sheets of square quads, one unit wide, with a corner at the origin.
import numpy
from mathutils.bvhtree import BVHTree

from wf_create.services.surface_topology import halves, triangle_tree


def quad_sheet(across: int, along: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    x, y = numpy.meshgrid(numpy.arange(across + 1), numpy.arange(along + 1), indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3).astype(float)
    corner = (numpy.arange(across)[:, None] * (along + 1) + numpy.arange(along)).reshape(-1)
    return points, numpy.stack((corner, corner + along + 1, corner + along + 2, corner + 1), axis=1)


def walls_of(points: numpy.ndarray, quads: numpy.ndarray) -> BVHTree:
    return triangle_tree(points, halves(quads))
