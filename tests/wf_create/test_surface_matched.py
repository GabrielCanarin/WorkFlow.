import math

import numpy
import pytest
from quad_sheets import quad_sheet, walls_of

from wf_create.services.polylines import Line
from wf_create.services.surface_matched import rows_along

pytestmark = pytest.mark.blender


def upright(x: float, start: float, end: float) -> Line:
    return Line(numpy.array([(x, start, 0.0), (x, end, 0.0)]))


def matched(points, quads, *lines):
    return rows_along(points, quads, lines, walls_of(points, quads))


def test_rows_along_finds_the_row_closest_to_a_line():
    points, quads = quad_sheet(10, 10)

    (row,) = matched(points, quads, upright(4.3, 0, 10))

    assert row.line == 0
    assert len(row.vertices) == 11
    assert (points[row.vertices, 0] == 4).all()


def test_rows_along_stops_where_the_line_ends():
    points, quads = quad_sheet(10, 10)

    (row,) = matched(points, quads, upright(4.3, 2, 8))

    assert sorted(points[row.vertices, 1]) == pytest.approx(range(2, 9))


def test_rows_along_bends_no_row_to_follow_a_slanted_line():
    points, quads = quad_sheet(10, 10)

    assert matched(points, quads, Line(numpy.array([(0.0, 0, 0), (10.0, 10, 0)]))) == []


def test_rows_along_gives_each_row_to_one_line():
    points, quads = quad_sheet(10, 10)

    rows = matched(points, quads, upright(4.3, 0, 10), upright(4.1, 0, 10))

    assert [row.line for row in rows] == [1]


def test_rows_along_goes_once_around_a_closed_line():
    points, quads = quad_sheet(32, 8)
    # Rolled up, the first column is on top of the last one.
    turn = points[:, 0] * math.tau / 32
    points = numpy.stack((5 * numpy.cos(turn), 5 * numpy.sin(turn), points[:, 1]), axis=1)
    quads = numpy.where(quads >= 32 * 9, quads - 32 * 9, quads)
    turn = numpy.linspace(0, math.tau, 200)
    ring = numpy.stack((5 * numpy.cos(turn), 5 * numpy.sin(turn), numpy.full(200, 4.2)), axis=1)

    (row,) = matched(points[: 32 * 9], quads, Line(ring, closed=True))

    assert row.vertices[0] == row.vertices[-1]
    assert len(set(row.vertices)) == 32


def test_rows_along_stays_on_the_wall_of_the_line():
    # Two walls of a thin sheet, half a quad apart, with the line on the lower one.
    points, quads = quad_sheet(10, 10)
    under = points - (0, 0, 0.3)
    both = numpy.concatenate((points, under))
    faces = numpy.concatenate((quads, quads[:, ::-1] + len(points)))
    line = Line(numpy.array([(4.0, 0, -0.3), (4.0, 10, -0.3)]))

    (row,) = matched(both, faces, line)

    assert min(row.vertices) >= len(points)
