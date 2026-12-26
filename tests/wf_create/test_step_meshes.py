import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.core.mirror import Plane
from wf_create.services.step_meshes import painted_on
from wf_create.services.surface_mirror import Seam, joined, one_side

pytestmark = pytest.mark.blender


def test_one_side_is_what_the_whole_mesh_was_joined_from():
    points, quads = quad_sheet(6, 6)
    planes = [Plane(0, 0.0)]
    whole = joined(points, quads, Seam.of(points, quads, planes))

    (half, faces), kept = one_side(*whole, planes)

    again = joined(half, faces, Seam.of(half, faces, kept))
    assert len(faces) == len(quads)
    assert {tuple(point) for point in again[0].tolist()} == {
        tuple(point) for point in whole[0].tolist()
    }


def test_one_side_keeps_a_mesh_with_quads_across_the_mirror_whole():
    points, quads = quad_sheet(6, 6)
    points -= (2.5, 0, 0)

    (whole, faces), planes = one_side(points, quads, [Plane(0, 0.0)])

    assert (whole == points).all()
    assert (faces == quads).all()
    assert not planes


def test_painted_on_keeps_the_paint_on_the_new_points(tmp_path):
    points, quads = quad_sheet(8, 8)
    original = {
        "points": points,
        "facing": numpy.tile((0.0, 0.0, 1.0), (len(points), 1)),
        "paint": numpy.where(points[:, 0] < 4, 1.0, 0.0),
    }
    moved = points + numpy.array((0.1, 0, 0))

    painted_on(original, (moved, quads), str(tmp_path / "made.npz"))

    with numpy.load(tmp_path / "made.npz") as made:
        assert made["paint"][points[:, 0] < 3].min() > 0.9
        assert made["paint"][points[:, 0] > 5].max() < 0.1
