import numpy
import pytest
from bent_sheets import bent_sheet, fold_line
from quad_sheets import quad_sheet
from surface_shapes import cube

from wf_create.services.corner_steps import choose, corners, reinforce
from wf_create.services.step_files import lines_of, loaded, saved_lines
from wf_create.services.surface_topology import halves

pytestmark = pytest.mark.blender

SIZE = 40


@pytest.fixture
def folded(tmp_path):
    # A sheet with one long corner, and quads whose rows run along it.
    points, quads, _ = bent_sheet(SIZE, 20.0)
    shape = {"points": points, "detailed": points, "triangles": halves(quads)}
    numpy.savez(tmp_path / "surface.npz", **shape, planes=numpy.zeros((0, 3)))
    numpy.savez(tmp_path / "clean.npz", **shape)
    corner = saved_lines("corner", [fold_line(SIZE, 20.0)])
    numpy.savez(tmp_path / "corners.npz", **shape, **corner)
    numpy.savez(tmp_path / "plain.npz", points=points, quads=quads)
    return tmp_path


def test_corners_keep_the_relief_beside_them_and_nowhere_else(tmp_path):
    box = cube(120)
    middle = (numpy.abs(box.points[:, :2]) < 0.05).all(axis=1) & (box.points[:, 2] == 1)
    detailed = box.points + middle[:, None] * (0, 0, 0.01)
    numpy.savez(
        tmp_path / "clean.npz", points=box.points, detailed=detailed, triangles=box.triangles
    )

    corners(0, str(tmp_path / "clean.npz"), str(tmp_path / "corners.npz"))

    found = loaded(str(tmp_path / "corners.npz"))
    edge = (numpy.abs(box.points) == 1).sum(axis=1) >= 2
    assert sum(line.length for line in lines_of(found, "corner")) == pytest.approx(24, rel=0.25)
    assert found["points"][edge] == pytest.approx(detailed[edge])
    assert found["points"][middle, 2].mean() < 1.007


def test_reinforce_writes_thinner_rows_beside_the_corner(folded):
    files = ("surface.npz", "clean.npz", "corners.npz", "plain.npz", "firm.npz")

    reinforce(2_000, *(str(folded / name) for name in files))

    made = loaded(str(folded / "firm.npz"))
    beside = numpy.abs(made["points"][:, 0] - 20) < 0.5
    assert SIZE**2 < len(made["quads"]) <= 2_000
    assert beside.sum() > SIZE + 1


@pytest.mark.parametrize(("slanted", "better"), [(False, True), (True, False)])
def test_choose_takes_the_rows_that_stay_on_the_corner(folded, slanted, better):
    points, quads = quad_sheet(SIZE, SIZE)
    if slanted:
        # The rows leave the corner one after the other.
        points[:, 0] += (points[:, 1] - 20) / 4
    across = points[:, 0].copy()
    points[:, 0], points[:, 2] = numpy.minimum(across, 20), -numpy.maximum(across - 20, 0)
    numpy.savez(folded / "other.npz", points=points, quads=quads)
    files = ("corners.npz", "plain.npz", "other.npz", "better.npy")

    choose(0, *(str(folded / name) for name in files))

    assert bool(numpy.load(folded / "better.npy")) is better


def test_choose_never_takes_quads_with_more_folds(folded):
    made = loaded(str(folded / "plain.npz"))
    made["points"][5 * (SIZE + 1) + 5, 0] += 1.5
    numpy.savez(folded / "other.npz", **made)
    files = ("corners.npz", "plain.npz", "other.npz", "better.npy")

    choose(0, *(str(folded / name) for name in files))

    assert not numpy.load(folded / "better.npy")
