import numpy
import pytest
from bent_sheets import bent_sheet, fold_line

from wf_create.core.mirror import Plane
from wf_create.services.polylines import Line
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_mirror import Seam
from wf_create.services.surface_reinforce import reinforced
from wf_create.services.surface_topology import counted_edges

pytestmark = pytest.mark.blender

SIZE, MANY = 24, 10_000


def held(fold: float, *, most: int = MANY, bend: float = 90.0, planes=()):
    points, quads, walls = bent_sheet(SIZE, fold)
    seam = Seam.of(points, quads, planes)
    return reinforced(points, quads, seam, [fold_line(SIZE, fold)], [bend], walls, most)


def test_reinforced_puts_the_row_on_the_corner_and_thinner_ones_beside_it():
    made = held(12.3)

    on = numpy.isclose(made.points[:, 0], 12.3, atol=0.1) & (made.points[:, 2] > -0.02)
    level = numpy.isclose(made.points[:, 1], 12, atol=0.2) & (made.points[:, 2] > -0.02)
    across = numpy.sort(made.points[level, 0])
    assert on.sum() == SIZE + 1
    assert across[-1] - across[-2] < 0.5
    assert across[5] - across[4] == pytest.approx(1, abs=0.1)
    assert not folded_vertices(made.points, made.quads).any()


def test_reinforced_adds_no_vertex_where_rows_meet_unevenly():
    made = held(12.0)

    pairs, uses = counted_edges(made.quads)
    inside = numpy.ones(len(made.points), dtype=bool)
    inside[pairs[uses == 1]] = False
    assert len(made.quads) > SIZE**2
    assert (numpy.bincount(pairs.ravel())[inside] == 4).all()


def test_reinforced_adds_no_more_quads_than_there_is_room_for():
    made = held(12.0, most=SIZE**2 + 30)

    assert SIZE**2 < len(made.quads) <= SIZE**2 + 30


def test_reinforced_leaves_a_mesh_whose_corner_hardly_bends():
    points, quads, _ = bent_sheet(SIZE, 12.0)

    made = held(12.0, bend=5.0)

    assert (made.points == points).all()
    assert (made.quads == quads).all()


def test_reinforced_stays_on_the_mirror():
    made = held(12.5, planes=[Plane(1, 0.0)])

    assert (made.seam.on[:, 0] == (made.points[:, 1] == 0)).all()
    assert made.seam.on.sum() > SIZE + 1


def test_reinforced_leaves_a_strip_that_goes_on_where_the_quads_are_narrow():
    points, quads, walls = bent_sheet(SIZE, 12.0)
    # The corner ends where the sheet narrows like a handle.
    slim = 0.35 + 0.65 * (points[:, 1] < 16)
    middle = (12, 0, -6)
    points = points * (1, 1, 1) + (slim[:, None] - 1) * (points - middle) * (1, 0, 1)
    short = Line(numpy.array([(12.0, 0.0, 0.0), (12.0, 15.0, 0.0)]))

    made = reinforced(points, quads, Seam.of(points, quads, []), [short], [90.0], walls, MANY)

    assert len(made.quads) == len(quads)
