import math

import numpy
import pytest
from surface_shapes import cylinder, ring

from wf_create.core.mirror import Plane
from wf_create.services.polylines import Line
from wf_create.services.surface_drawn import (
    beside_guides,
    drawn_on_part,
    guides,
    on_the_side,
    rings_apart,
    small_rings,
    with_reflections,
)
from wf_create.services.surface_topology import triangle_tree

pytestmark = pytest.mark.blender

QUAD = 0.1
MIRROR = (Plane(0, 0.0),)


def straight(start: tuple, end: tuple, count: int = 40) -> Line:
    return Line(numpy.linspace(start, end, count))


def circle(middle, radius: float = 0.3) -> Line:
    turn = numpy.linspace(0, math.tau, 60)
    x, y = radius * numpy.cos(turn), radius * numpy.sin(turn)
    return Line(numpy.stack((x, y, 0 * x), axis=1) + middle, True)


def test_drawn_on_part_cuts_a_line_exactly_at_the_mirror():
    (part,) = drawn_on_part([Line(numpy.array([[-0.2, 0, 0], [1.0, 0, 0]]))], [Plane(0, 0.0, 1)])[
        :1
    ]

    assert part.points[:, 0].min() == 0
    assert part.points[:, 0].max() == 1


def test_drawn_on_part_brings_over_a_line_of_the_side_that_is_not_made():
    parts = drawn_on_part([straight((-1, 0, 0), (-0.5, 1, 0))], [Plane(0, 0.0, 1)])

    assert len(parts) == 1
    assert parts[0].points[0] == pytest.approx((1, 0, 0))


def test_guides_without_a_drawing_are_none():
    assert guides([], [straight((0, 0, 0), (1, 0, 0))], [], QUAD) == []


def test_guides_put_a_drawn_line_on_the_corner_it_follows():
    corner = straight((0, 0, 0), (1, 0, 0))
    drawn = straight((0, 0.06, 0), (1, 0.06, 0))

    (guide,) = guides([drawn], [corner], [], QUAD)

    assert numpy.abs(guide.points[:, 1]).max() < 1e-6


def test_guides_keep_a_drawn_line_that_crosses_a_corner():
    corner = straight((0, 0, 0), (1, 0, 0))
    drawn = straight((0.5, -0.5, 0), (0.5, 0.5, 0))

    (guide,) = guides([drawn], [corner], [], QUAD)

    assert numpy.abs(guide.points[:, 0] - 0.5).max() < 1e-6


def test_guides_drop_a_line_drawn_twice():
    twice = [straight((0, 0, 0), (1, 0, 0)), straight((0, 0.03, 0), (1, 0.03, 0))]

    assert len(guides(twice, [], [], QUAD)) == 1


def test_guides_leave_the_mirror_itself_alone():
    drawn = straight((0.02, 0, 0), (0.02, 1, 0))

    assert guides([drawn], [], [Plane(0, 0.0, 1)], QUAD) == []


def on_the_limb(radius: float, height: float, turn: numpy.ndarray | None = None) -> Line:
    closed = turn is None
    turn = numpy.linspace(0, math.tau, 60) if closed else turn
    angle = radius * numpy.cos(turn)
    points = (numpy.cos(angle), numpy.sin(angle), height + radius * numpy.sin(turn))
    return Line(numpy.stack(points, axis=1), closed)


def rings(lines: list[Line], quad: float, planes=(), surface=None):
    surface = surface or cylinder()
    return small_rings(lines, planes, triangle_tree(surface.points, surface.triangles), quad)


def test_small_rings_are_the_closed_ones_around_a_place_not_around_the_limb():
    turn = numpy.linspace(0, math.tau, 60)
    around = Line(numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn + 3.5), axis=1), True)
    elbow = on_the_limb(0.4, 1.5)
    open_line = straight((-1, 0, 1), (-1, 0, 3))

    small, others = rings([around, elbow, open_line], 0.4)

    assert small == [elbow]
    assert others == [around, open_line]


def test_small_rings_leave_out_one_many_quads_wide():
    elbow = on_the_limb(0.4, 2)

    assert rings([elbow], 0.2) == ([elbow], [])
    assert rings([elbow], 0.07) == ([], [elbow])


def test_small_rings_leave_out_one_beside_another_line():
    mouth, chin = on_the_limb(0.4, 2), on_the_limb(0.7, 2)

    assert rings([mouth, chin], 0.15) == ([], [mouth, chin])


def test_small_rings_keep_one_that_another_line_ends_at():
    elbow, arm = on_the_limb(0.4, 2), straight((1, 0, 2.6), (1, 0, 3.8))

    assert rings([elbow, arm], 0.2) == ([elbow], [arm])


def test_small_rings_join_a_half_with_its_reflection():
    half = on_the_limb(0.4, 2, numpy.linspace(-math.pi / 2, math.pi / 2, 30))

    (ring,), others = rings([half], 0.2, [Plane(1, 0.0)])

    assert others == []
    assert ring.closed
    assert ring.points[:, 1].min() == pytest.approx(-ring.points[:, 1].max())


def test_small_rings_see_the_reflection_of_the_other_lines():
    # Around the mouth on one side of the mirror and around the chin on the other.
    mouth = on_the_limb(0.4, 2)
    chin = Line(on_the_limb(0.7, 2).points * (-1, 1, 1), True)

    assert rings([mouth, chin], 0.15, [Plane(0, 0.0)]) == ([], [mouth, chin])


def test_small_rings_leave_a_line_along_the_mirror_alone():
    height = numpy.linspace(1, 2, 30)
    away = 0.05 * numpy.sin(math.pi * (height - 1))
    along = Line(numpy.stack((numpy.cos(away), numpy.sin(away), height), axis=1))

    assert rings([along], 0.2, [Plane(1, 0.0)]) == ([], [along])


def test_small_rings_leave_out_a_ring_with_nothing_inside():
    # On the top of a ring, around its hole.
    line = circle((0, 0, 0.35), 0.8)

    assert rings([line], 0.4, surface=ring()) == ([], [line])


def test_on_the_side_brings_every_circle_over_once():
    inside, crossing = on_the_side(
        [circle((1, 0, 0)), circle((-1, 0, 0)), circle((-3, 0, 0))], MIRROR
    )

    assert crossing == []
    assert sorted(round(float(line.points[:-1, 0].mean()), 2) for line in inside) == [1, 3]


@pytest.mark.parametrize("middle", [0.1, -0.1])
def test_on_the_side_makes_a_circle_that_crosses_alike_on_both_sides(middle):
    inside, (mouth,) = on_the_side([circle((middle, 0, 0))], MIRROR)

    assert inside == []
    assert mouth.closed
    assert (mouth.points[0] == mouth.points[-1]).all()
    assert mouth.points[:, 0].max() == pytest.approx(0.4, abs=0.01)
    assert mouth.points[:, 0].min() == pytest.approx(-mouth.points[:, 0].max())


def test_on_the_side_leaves_a_circle_that_only_touches_the_mirror_as_it_is():
    line = circle((0.3, 0, 0))
    line.points[:, 0] -= line.points[:, 0].min()

    _, (same,) = on_the_side([line], MIRROR)

    assert same is line


def test_with_reflections_adds_the_other_side_but_not_of_one_that_is_its_own():
    pair = with_reflections(circle((1, 0, 0)), MIRROR)

    assert [round(float(line.points[:-1, 0].mean()), 2) for line in pair] == [1, -1]
    assert len(with_reflections(circle((0, 0, 0)), MIRROR)) == 1


def test_beside_guides_leaves_out_what_runs_along_with_a_drawn_line():
    drawn = straight((0, 0, 0), (2, 0, 0))
    along, far = straight((0, 0.2, 0), (2, 0.2, 0)), straight((0, 0.5, 0), (2, 0.5, 0))
    across = straight((1, -1, 0), (1, 1, 0))

    assert beside_guides([along, far, across], [drawn], QUAD) == [far, across]
    assert beside_guides([along], [], QUAD) == [along]


def test_beside_guides_keeps_the_rest_of_a_line_that_leaves_the_drawn_one():
    drawn = straight((0, 0, 0), (1, 0, 0))

    (left,) = beside_guides([straight((0, 0.1, 0), (3, 0.1, 0), 120)], [drawn], QUAD)

    assert left.points[:, 0].min() == pytest.approx(1.25, abs=0.06)
    assert left.points[:, 0].max() == pytest.approx(3)


def test_rings_apart_keep_the_longest_around_a_place_away_from_the_drawing():
    wall = triangle_tree(
        numpy.array([(-9.0, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)]),
        numpy.array([(0, 1, 2), (0, 2, 3)]),
    )
    rim, inner, other = circle((2, 0, 0)), circle((2, 0, 0), 0.2), circle((-2, 3, 0))
    drawn = circle((-2, 3, 0), 0.32)

    assert rings_apart([inner, rim, other], [], [], wall, QUAD) == [rim, other]
    assert rings_apart([inner, rim, other], [drawn], [], wall, QUAD) == [rim]
