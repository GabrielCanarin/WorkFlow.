from dataclasses import replace

import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.core.mirror import Plane
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_matched import Row
from wf_create.services.surface_mirror import Seam
from wf_create.services.surface_support import NARROW, Supported, supported, widths
from wf_create.services.surface_topology import counted_edges

pytestmark = pytest.mark.blender

ACROSS = 20
FEWER, MANY = 425, 10_000


def sheet_with(*rows: Row) -> Supported:
    points, quads = quad_sheet(ACROSS, ACROSS)
    return Supported(points, quads, Seam.of(points, quads, []), list(rows), frozenset({0, 1}))


def row_at(place: int, axis: int = 0, line: int = 0) -> Row:
    points, _ = quad_sheet(ACROSS, ACROSS)
    return Row(line, numpy.flatnonzero(points[:, axis] == place).tolist())


def test_supported_splits_the_whole_row_on_each_side_of_a_corner():
    made = supported(sheet_with(row_at(10)), MANY)

    beside = numpy.unique(made.points[:, 0])
    assert len(made.quads) == ACROSS * (ACROSS + 2)
    assert beside[(beside > 9) & (beside < 11)] == pytest.approx([10 - NARROW, 10, 10 + NARROW])


def test_supported_adds_no_vertex_where_rows_meet_unevenly():
    made = supported(sheet_with(row_at(10), row_at(5, axis=1, line=1)), MANY)

    pairs, uses = counted_edges(made.quads)
    inside = numpy.ones(len(made.points), dtype=bool)
    inside[pairs[uses == 1]] = False
    assert len(made.quads) == (ACROSS + 2) ** 2
    assert (numpy.bincount(pairs.ravel())[inside] == 4).all()


def test_supported_gives_the_rows_the_vertices_that_split_them():
    made = supported(sheet_with(row_at(10), row_at(5, axis=1, line=1)), MANY)

    for row, axis, place in zip(made.rows, (0, 1), (10, 5), strict=True):
        ways = numpy.diff(made.points[row.vertices], axis=0)
        assert len(row.vertices) == ACROSS + 3
        assert (made.points[row.vertices, axis] == place).all()
        assert ways[:, 1 - axis].min() > 0


def test_supported_stops_before_there_are_too_many_quads():
    made = supported(sheet_with(row_at(10)), FEWER)

    assert ACROSS**2 < len(made.quads) <= FEWER


def test_supported_leaves_a_row_that_is_narrow_already():
    sheet = sheet_with(row_at(10))
    once = supported(sheet, MANY)

    again = supported(once, MANY)

    assert len(again.quads) == len(once.quads)


def test_supported_without_corners_changes_nothing():
    sheet = sheet_with()

    assert supported(sheet, MANY) is sheet


def test_supported_leaves_a_row_on_a_corner_that_is_not_sharp():
    sheet = replace(sheet_with(row_at(10)), sharp=frozenset())

    assert supported(sheet, MANY) is sheet


def test_widths_grow_from_a_split_corner_to_the_others():
    made = supported(sheet_with(row_at(10)), MANY)
    grid = Grid.of(made.quads, len(made.points))

    wanted = widths(made.points, made, grid)

    middles = made.points[grid.pairs].mean(axis=1)
    beside = (middles[:, 1] == 10) & (middles[:, 0] > 10)
    across = wanted[beside][middles[beside, 0].argsort()]
    assert (numpy.diff(across[:5]) > 0).all()
    assert across[0] < NARROW
    assert across[5] > 0.9


def test_widths_are_all_the_same_without_a_split():
    sheet = sheet_with(row_at(10))
    grid = Grid.of(sheet.quads, len(sheet.points))

    assert (widths(sheet.points, sheet, grid) == 1).all()


def test_supported_keeps_the_seam_of_a_mirror():
    points, quads = quad_sheet(ACROSS, ACROSS)
    seam = Seam.of(points, quads, [Plane(1, 0.0)])

    made = supported(Supported(points, quads, seam, [row_at(10)], frozenset({0})), MANY)

    assert (made.seam.on[:, 0] == (made.points[:, 1] == 0)).all()
