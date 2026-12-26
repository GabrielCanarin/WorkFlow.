import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.services.polylines import Line
from wf_create.services.surface_corners import (
    bend_of,
    broad_corners,
    held,
    nearness,
    strong_corners,
)
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

QUAD = 3.0


def marked_sheet(profile, quads_long: int) -> Surface:
    # A sheet raised by the profile across it, along a stretch of its middle.
    points, triangles = flat(80, 80)
    along = numpy.abs(points[:, 1] - 40) <= quads_long * QUAD / 2
    points[:, 2] = numpy.where(along, profile(points[:, 0]), 0)
    return Surface.of(points, triangles)


def groove(x: numpy.ndarray) -> numpy.ndarray:
    return numpy.where(numpy.abs(x - 40) < 1.5, -1.5, 0)


def step(x: numpy.ndarray) -> numpy.ndarray:
    # A quad high, and back to nothing in a gentle slope.
    return numpy.where(x > 40, numpy.maximum(3 - (x - 40) / 10, 0), 0)


def straight(x: float, length: float, start: float = 0.0) -> Line:
    y = numpy.linspace(start, start + length, 50)
    return Line(numpy.stack((numpy.full_like(y, x), y, numpy.zeros_like(y)), axis=1))


def test_strong_corners_of_a_cube_are_its_edges():
    box = cube(60)

    corners = strong_corners(box, 0.1)

    assert sum(line.length for line in corners) == pytest.approx(24, rel=0.25)
    for line in corners:
        assert numpy.median(numpy.sort(numpy.abs(line.points), axis=1)[:, 1:]) > 0.9


def test_strong_corners_leave_out_a_scratch():
    assert strong_corners(marked_sheet(groove, 10), QUAD) == []


def test_strong_corners_keep_a_groove_too_long_for_a_scratch():
    assert strong_corners(marked_sheet(groove, 20), QUAD)


def test_strong_corners_keep_the_rim_of_a_plate_as_short_as_a_scratch():
    rims = strong_corners(marked_sheet(step, 15), QUAD)

    beside = [numpy.abs(line.points[:, 0] - 40) < QUAD for line in rims]
    assert max(near.sum() for near in beside) > 20


def test_strong_corners_of_a_smooth_sheet_are_none():
    assert strong_corners(marked_sheet(numpy.zeros_like, 10), QUAD) == []


def test_nearness_goes_from_one_at_the_lines_to_nothing():
    points = numpy.array([(x, 5.0, 0) for x in (0, 1, 1.5, 2, 9)])

    near = nearness(points, [straight(0, 10)], 1.0, 1.0, 2.0)

    assert near == pytest.approx([1, 1, 0.5, 0, 0], abs=1e-3)
    assert (nearness(points, [], 1.0, 1.0, 2.0) == 0).all()


def test_bend_of_an_edge_of_a_cube_is_square():
    edge = Line(numpy.array([(1.0, y, 1.0) for y in numpy.linspace(-0.8, 0.8, 30)]))

    assert bend_of(edge, cube(60).tree(), 0.1) == pytest.approx(90, abs=1)


def test_broad_corners_find_a_soft_ridge_the_strong_ones_miss():
    def ridge(x: numpy.ndarray) -> numpy.ndarray:
        # Rounded over a quad and a half.
        return -0.7 * numpy.hypot(x - 40, 3)

    points, triangles = flat(80, 80)
    points[:, 2] = ridge(points[:, 0])
    surface = Surface.of(points, triangles)
    known = strong_corners(surface, 2.0)

    broad = broad_corners(surface, 2.0, known)

    assert known == []
    assert any(numpy.abs(line.points[:, 0] - 40).max() < 2.0 for line in broad)
    assert broad_corners(surface, 2.0, broad) == []


def test_held_cuts_a_line_where_it_turns_sharply():
    across = numpy.linspace(-0.9, 0.9, 40)
    first = numpy.stack((across, numpy.full(40, -0.9), numpy.ones(40)), axis=1)
    second = numpy.stack((numpy.full(40, 0.9), across, numpy.ones(40)), axis=1)

    pieces = held([Line(numpy.concatenate((first, second[1:])))], cube(60).tree(), 0.1)

    assert sorted(round(piece.length, 1) for piece in pieces) == pytest.approx([1.8, 1.8], abs=0.1)
