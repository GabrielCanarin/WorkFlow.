import numpy
import pytest
from near_twins import egg_ring, on_the_knob, ring_with_a_knob
from surface_shapes import cube, flat, ring
from test_surface_coarse import sheet

from wf_create.services.surface_topology import Surface
from wf_create.services.twin_steps import compare, count_flaws, sew

pytestmark = pytest.mark.blender


def compared(folder, surface: Surface, *heat: str) -> dict[str, numpy.ndarray]:
    points = surface.points / numpy.ptp(surface.points, axis=0).max()
    numpy.savez(folder / "clean.npz", points=points, triangles=surface.triangles)
    compare(2_000, "2000", str(folder / "clean.npz"), str(folder / "twin.npz"), *heat)
    with numpy.load(folder / "twin.npz") as found:
        return dict(found)


def test_compare_finds_nothing_apart_on_a_shape_with_two_equal_sides(tmp_path):
    found = compared(tmp_path, ring())

    assert found["alike"]
    assert not found["apart"].any()


def test_compare_tells_the_knob_from_the_rest(tmp_path):
    surface = ring_with_a_knob()

    found = compared(tmp_path, surface)

    knob = numpy.linalg.norm(surface.points - egg_ring().points, axis=1) > 0.05
    assert found["alike"]
    assert found["apart"][knob].all()
    assert not found["apart"][~on_the_knob(surface.points)].any()


def test_compare_leaves_a_shape_without_two_equal_sides_as_it_is(tmp_path):
    whole = cube()
    lopsided = whole.points * (1, 1, 0.3) * (1 + 0.5 * whole.points[:, :1] * (0, 1, 1))
    lopsided[:, 0] += 0.7 * lopsided[:, 1]

    assert not compared(tmp_path, Surface.of(lopsided, whole.triangles))["alike"]


def test_compare_leaves_a_shape_that_is_hot_on_one_side_as_it_is(tmp_path):
    whole = ring()
    points = whole.points / numpy.ptp(whole.points, axis=0).max()
    # Hot towards +X and +Y: no upright mirror along an axis has two sides alike.
    hot = numpy.repeat((points[:, :1] + points[:, 1:2] > 0).astype(float), 5, axis=1)
    numpy.savez(tmp_path / "heat.npz", points=points, triangles=whole.triangles, levels=hot)

    assert not compared(tmp_path, whole, str(tmp_path / "heat.npz"))["alike"]


def half_sheet(folder) -> dict[str, numpy.ndarray]:
    # A flat shape and quads over the left half of it alone.
    points, triangles = flat(20, 20)
    numpy.savez(folder / "clean.npz", detailed=points / 20, points=points / 20, triangles=triangles)
    points, quads = sheet(5, 10)
    return {"points": points * (0.5, 1, 1), "quads": quads}


def test_count_flaws_counts_the_part_of_the_shape_that_is_lost(tmp_path):
    laid = half_sheet(tmp_path)
    numpy.savez(tmp_path / "fitted.npz", **laid)

    # Thirty sides are open, and the forty-five quads too far from the others are missing.
    assert counted(tmp_path, apart=False) == pytest.approx(30 + 15 * 45, abs=30)


def test_count_flaws_leaves_out_what_only_one_side_has(tmp_path):
    laid = half_sheet(tmp_path)
    numpy.savez(tmp_path / "fitted.npz", **laid)

    assert counted(tmp_path, apart=True) == pytest.approx(30)


def counted(folder, *, apart: bool) -> float:
    # The plane is beside the sheet, so that all of it is on the side that was made.
    twin = {"turn": 0.0, "place": -1.0, "apart": numpy.full(21 * 21, apart)}
    numpy.savez(folder / "twin.npz", **twin)
    names = ("clean.npz", "twin.npz", "fitted.npz", "flaws.npy")
    count_flaws(0, "1", *(str(folder / name) for name in names))
    return float(numpy.load(folder / "flaws.npy"))


def test_sew_refuses_quads_that_lose_too_much_of_the_shape(tmp_path):
    laid = half_sheet(tmp_path)
    numpy.savez(tmp_path / "surface.npz", smooth=0.0)
    numpy.savez(tmp_path / "twin.npz", turn=0.0, place=0.0)
    part, quad = numpy.full(50, -1), 0.1
    numpy.savez(tmp_path / "divided.npz", part=part, quad=quad, **laid)

    names = ("surface.npz", "clean.npz", "twin.npz", "divided.npz", "fitted.npz")
    with pytest.raises(ValueError, match="do not fit"):
        sew(0, *(str(tmp_path / name) for name in names))
