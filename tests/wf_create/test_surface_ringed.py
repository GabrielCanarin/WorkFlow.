import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.services.surface_matched import Row
from wf_create.services.surface_mirror import Seam
from wf_create.services.surface_ringed import ringed
from wf_create.services.surface_support import Supported
from wf_create.services.surface_topology import counted_edges

pytestmark = pytest.mark.blender

ACROSS, MANY = 30, 10_000
NOWHERE = numpy.zeros((0, 3))


def sheet_with_a_corner() -> Supported:
    # A corner that starts and ends inside the sheet.
    points, quads = quad_sheet(ACROSS, ACROSS)
    along = (points[:, 0] == 15) & (points[:, 1] >= 8) & (points[:, 1] <= 22)
    row = Row(0, numpy.flatnonzero(along).tolist())
    return Supported(points, quads, Seam.of(points, quads, []), [row], frozenset({0}))


def test_ringed_closes_a_row_around_a_corner_inside_the_mesh():
    sheet = sheet_with_a_corner()

    made = ringed(sheet, {0: 90.0}, MANY, NOWHERE)

    pairs, uses = counted_edges(made.quads)
    border = numpy.unique(pairs[uses == 1])
    assert len(sheet.quads) < len(made.quads) < 1.1 * len(sheet.quads)
    # No vertex of the sheet itself moved, and its outline is the only border.
    assert (made.points[: len(sheet.points)] == sheet.points).all()
    assert border.max() < len(sheet.points)
    assert len(border) == 4 * ACROSS


def test_ringed_leaves_a_corner_that_is_not_worth_it():
    sheet = sheet_with_a_corner()

    assert ringed(sheet, {}, MANY, NOWHERE) is sheet


def test_ringed_stays_away_from_where_the_quads_have_no_room():
    sheet = sheet_with_a_corner()
    crowded = sheet.points[sheet.rows[0].vertices]

    assert ringed(sheet, {0: 90.0}, MANY, crowded) is sheet


def test_ringed_adds_no_more_quads_than_there_is_room_for():
    sheet = sheet_with_a_corner()

    assert ringed(sheet, {0: 90.0}, len(sheet.quads) + 5, NOWHERE) is sheet
