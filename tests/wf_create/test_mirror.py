import pytest

from wf_create.core.mirror import Plane, mirrors_itself, nearly_alike, part_quads


@pytest.mark.parametrize(("axes", "part"), [("", 12_000), ("X", 6_000), ("XZ", 3_000)])
def test_part_quads_halves_for_every_plane(axes, part):
    planes = [Plane("XYZ".index(axis), 0.0) for axis in axes]

    assert part_quads(12_000, planes) == part


def test_part_quads_leaves_at_least_one():
    assert part_quads(1, [Plane(0, 0.0)] * 3) == 1


@pytest.mark.parametrize(("share", "alone"), [(0.8, False), (0.93, True), (1.0, True)])
def test_share_says_when_an_axis_turns_on(share, alone):
    assert mirrors_itself(share) is alone


@pytest.mark.parametrize(("side", "place"), [(1, 0.3), (-1, 0.7)])
def test_with_spare_moves_the_plane_away_from_the_side_it_keeps(side, place):
    assert Plane(0, 0.5, side).with_spare(0.2).place == pytest.approx(place)


@pytest.mark.parametrize(
    ("share", "different", "alike"),
    [(0.95, 0.0, True), (0.95, 0.15, True), (0.95, 0.18, False), (0.8, 0.0, False)],
)
def test_nearly_alike_wants_a_match_and_little_that_differs(share, different, alike):
    assert nearly_alike(share, different) is alike
