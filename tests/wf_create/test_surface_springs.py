import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.services.surface_grid import Grid
from wf_create.services.surface_springs import settled_springs

pytestmark = pytest.mark.blender


def test_settled_springs_reaches_the_edges_it_is_given():
    points, quads = quad_sheet(8, 8)
    pairs = Grid.of(quads, len(points)).pairs
    wider = points * (1.5, 1, 1)
    anchor = numpy.zeros(len(points))
    anchor[0] = 1.0

    laid = settled_springs(
        points, pairs, wider[pairs[:, 1]] - wider[pairs[:, 0]], goal=points, anchor=anchor
    )

    assert laid == pytest.approx(wider, abs=0.02)


def test_settled_springs_leaves_a_firm_vertex_at_its_goal():
    points, quads = quad_sheet(8, 8)
    pairs = Grid.of(quads, len(points)).pairs
    goal, anchor = points.copy(), numpy.full(len(points), 0.01)
    goal[40, 2], anchor[40] = 1.0, 1e3

    laid = settled_springs(
        points, pairs, points[pairs[:, 1]] - points[pairs[:, 0]], goal=goal, anchor=anchor
    )

    assert laid[40, 2] == pytest.approx(1, abs=0.02)
    assert 0 < laid[41, 2] < 1
