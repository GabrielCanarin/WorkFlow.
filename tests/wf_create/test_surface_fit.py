import math

import numpy
import pytest
from mathutils.bvhtree import BVHTree

from wf_create.core.mirror import Plane
from wf_create.services.surface_fit import (
    fit_quads,
    folded_vertices,
    split_like,
    unfolded,
    without_crumbs,
)
from wf_create.services.surface_mirror import Seam

pytestmark = pytest.mark.blender


def grid(side: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    line = numpy.linspace(-1, 1, side + 1)
    x, y = numpy.meshgrid(line, line, indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    corner = (numpy.arange(side)[:, None] * (side + 1) + numpy.arange(side)).reshape(-1)
    return points, numpy.stack((corner, corner + side + 1, corner + side + 2, corner + 1), axis=1)


def dome(points: numpy.ndarray) -> numpy.ndarray:
    height = 0.3 * numpy.cos(points[:, 0] * math.pi / 2) * numpy.cos(points[:, 1] * math.pi / 2)
    return numpy.column_stack((points[:, :2], height))


def dome_surface() -> BVHTree:
    points, quads = grid(80)
    return BVHTree.FromPolygons(dome(points).tolist(), quads.tolist())


def test_fit_quads_lays_every_vertex_on_the_surface():
    points, quads = grid(12)
    surface = dome_surface()

    fitted = fit_quads(points, quads, surface)

    assert max(surface.find_nearest(point)[3] for point in fitted.tolist()) < 1e-5
    assert not folded_vertices(fitted, quads).any()


def test_fit_quads_keeps_the_seam_on_its_plane_and_on_the_surface():
    points, quads = grid(12)
    points = points[:, :] * (0.5, 1, 1) + (0.5, 0, 0)
    seam = Seam.of(points, quads, [Plane(0, 0.0)])

    laid = fit_quads(points, quads, dome_surface(), seam.hold)

    middle = laid[seam.on[:, 0]]
    assert len(middle) == 13
    assert (middle[:, 0] == 0).all()
    assert middle[:, 2] == pytest.approx(dome(middle)[:, 2], abs=2e-3)


def test_split_like_starts_each_quad_at_the_diagonal_on_the_surface():
    # A roof whose top runs from the second corner to the fourth.
    points = numpy.array([(0.0, 0, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)])
    roof = BVHTree.FromPolygons(points.tolist(), [(1, 2, 3), (1, 3, 0)])

    assert split_like(points, numpy.array([(0, 1, 2, 3)]), roof).tolist() == [[1, 2, 3, 0]]
    assert split_like(points, numpy.array([(1, 2, 3, 0)]), roof).tolist() == [[1, 2, 3, 0]]


def test_fit_quads_opens_a_folded_quad_and_leaves_the_rest():
    points, quads = grid(24)
    surface = dome_surface()
    straight = fit_quads(points, quads, surface)
    crossed = points.copy()
    middle = 12 * 25 + 12
    crossed[[middle, middle + 1]] = crossed[[middle + 1, middle]]
    assert folded_vertices(crossed, quads).any()

    fitted = fit_quads(crossed, quads, surface)

    assert not folded_vertices(fitted, quads).any()
    assert fitted[:25] == pytest.approx(straight[:25], abs=1e-5)


def test_fit_quads_brings_back_a_vertex_thrown_away():
    points, quads = grid(12)
    points[6 * 13 + 6] = (0, 0, 50)

    fitted = fit_quads(points, quads, dome_surface())

    assert numpy.linalg.norm(fitted[6 * 13 + 6] - (0, 0, 0.3)) < 0.1


def test_folded_vertices_marks_only_the_corners_of_the_folded_quad():
    points = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)], float)
    quads = numpy.array([(0, 1, 2, 3), (1, 4, 5, 2)])
    assert not folded_vertices(points, quads).any()

    points[4] = (0.5, 0.9, 0)

    assert folded_vertices(points, quads).tolist() == [False, True, True, False, True, True]


def test_without_crumbs_drops_only_parts_smaller_than_a_quad():
    points, quads = grid(4)
    count = len(points)
    crumb, small_part = points * 0.05 + (3, 0, 0), points + numpy.array((6, 0, 0))

    kept, faces = without_crumbs(
        numpy.concatenate((crumb, points, small_part)),
        numpy.concatenate((quads, quads + count, quads + 2 * count)),
    )

    assert kept == pytest.approx(numpy.concatenate((points, small_part)))
    assert (faces == numpy.concatenate((quads, quads + count))).all()


def test_without_crumbs_keeps_a_mesh_in_one_part():
    points, quads = grid(4)

    kept, faces = without_crumbs(points, quads)

    assert (kept == points).all()
    assert (faces == quads).all()


def test_unfolded_opens_a_vertex_pushed_over_its_neighbours():
    points, quads = grid(8)
    pushed = points.copy()
    pushed[4 * 9 + 4, 0] += 0.35

    opened = unfolded(pushed, quads, BVHTree.FromPolygons(points.tolist(), quads.tolist()))

    assert folded_vertices(pushed, quads).any()
    assert not folded_vertices(opened, quads).any()
