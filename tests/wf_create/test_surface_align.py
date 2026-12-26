import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.services.surface_align import aligned, planned_ways
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_topology import Surface, halves

pytestmark = pytest.mark.blender

ROUNDS = 10


def held(points):
    return points


def plan(way) -> tuple[Surface, numpy.ndarray]:
    points, quads = quad_sheet(24, 24)
    surface = Surface.of(points - (4, 4, 0), halves(quads))
    return surface, numpy.tile(numpy.array(way, dtype=float), (len(surface.triangles), 1))


def slant(points: numpy.ndarray, quads: numpy.ndarray) -> float:
    # How far the edges are from the axes, as a sine.
    ends = points[Grid.of(quads, len(points)).pairs]
    ways = numpy.abs(ends[:, 1] - ends[:, 0])
    return float((ways[:, :2].min(axis=1) / numpy.linalg.norm(ways, axis=1)).mean())


def test_aligned_straightens_wavy_rows_along_the_plan():
    points, quads = quad_sheet(16, 16)
    wavy = points + 0.4 * numpy.sin(points[:, [1]]) * (1, 0, 0)

    laid = aligned(
        wavy, quads, *plan((1, 0, 0)), held, numpy.zeros(len(points), dtype=bool), ROUNDS
    )

    assert slant(laid, quads) < 0.3 * slant(wavy, quads)


def test_aligned_moves_nothing_that_is_fixed():
    points, quads = quad_sheet(16, 16)
    wavy = points + 0.4 * numpy.sin(points[:, [1]]) * (1, 0, 0)
    fixed = points[:, 0] == 8

    laid = aligned(wavy, quads, *plan((1, 0, 0)), held, fixed, ROUNDS)

    assert (laid[fixed] == wavy[fixed]).all()


def test_planned_ways_picks_the_closest_of_the_four_and_says_where_there_is_no_plan():
    surface, directions = plan((1, 0, 0))
    directions[surface.middles()[:, 0] > 10] = (0, 0, 1)
    middles = numpy.array([(5.2, 5.1, 0), (5.2, 5.1, 0), (15.2, 5.1, 0)])
    edges = numpy.array([(-1, 0.2, 0), (0.1, 1, 0), (1, 0, 0)])
    up = numpy.tile((0.0, 0.0, 1.0), (3, 1))

    ways, clear = planned_ways(surface.tree(), surface, directions, middles, edges, up, 1.0)

    assert ways[:2] == pytest.approx(numpy.array([(-1, 0, 0), (0, 1, 0)]))
    assert clear.tolist() == [True, True, False]
