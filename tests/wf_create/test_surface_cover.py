import pytest
from quad_sheets import quad_sheet

from wf_create.services.surface_cover import covering
from wf_create.services.surface_fit import folded_vertices

pytestmark = pytest.mark.blender


def test_covering_puts_a_rim_that_slid_away_back():
    points, quads = quad_sheet(12, 12)
    slid = points.copy()
    slid[points[:, 0] == 12, 0] -= 0.7

    kept = covering(points, slid, quads, points)

    assert (kept[points[:, 0] == 12] == points[points[:, 0] == 12]).all()


def test_covering_keeps_moves_that_leave_nothing_bare():
    points, quads = quad_sheet(12, 12)
    moved = points.copy()
    moved[6 * 13 + 6] += (0.2, 0.1, 0)

    assert (covering(points, moved, quads, points) == moved).all()


def test_covering_undoes_the_folds_a_move_made():
    points, quads = quad_sheet(12, 12)
    moved = points.copy()
    moved[6 * 13 + 6, 0] += 1.6

    kept = covering(points, moved, quads, points)

    assert folded_vertices(moved, quads).any()
    assert not folded_vertices(kept, quads).any()
