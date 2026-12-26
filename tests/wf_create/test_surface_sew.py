import math

import numpy
import pytest
from surface_shapes import flat
from test_surface_coarse import sheet, walls

from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_sew import border_places, flaws, sewn, thinned_out

pytestmark = pytest.mark.blender


def opened_sheet() -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # Twelve quads each way with the four times four in the middle taken out, and the loop around.
    points, quads = sheet(12, 12)
    middle = points[quads].mean(axis=1)[:, :2]
    rest = quads[(numpy.abs(middle - 0.5) > 1 / 6).any(axis=1)]
    loop = min(border_loops(rest), key=len)
    return points, rest, numpy.array(loop)


def test_border_places_puts_the_corners_on_whole_vertices():
    points, _, opening = opened_sheet()
    part, triangles = flat(9, 9)
    part = part / 9 / 3 + (1 / 3, 1 / 3, 0)
    corners = numpy.array([0, 4, 9, 90, 99])

    places = border_places(part, corners, triangles, [points[opening]])

    outline = numpy.array(border_loops(triangles)[0])[::-1]
    ahead = numpy.diff(places[outline, 0], append=places[outline[:1], 0]) % 16
    assert places[outline, 1].tolist() == [16] * 36
    assert not numpy.delete(places, outline, axis=0).any()
    assert places[corners, 0] == pytest.approx(places[corners, 0].round())
    assert ahead.min() > 0
    assert ahead.sum() == pytest.approx(16)


def test_sewn_fills_the_opening_vertex_by_vertex():
    points, rest, opening = opened_sheet()
    part, quads = sheet(4, 4)
    part = part / 3 + (1 / 3 + 0.01, 1 / 3, 0)

    made = sewn(part, quads, points, [opening], walls(*sheet(12, 12)))

    whole = numpy.concatenate((points, made.points))
    faces = numpy.concatenate((rest, made.quads))
    assert len(made.points) == 9
    assert [len(loop) for loop in border_loops(faces)] == [48]
    assert flaws(whole, faces) == 48


def test_sewn_with_another_count_along_the_border_gives_nothing():
    points, _, opening = opened_sheet()
    part, quads = sheet(5, 4)

    made = sewn(part / 3 + (1 / 3, 1 / 3, 0), quads, points, [opening], walls(*sheet(12, 12)))

    assert made is None


def test_flaws_counts_what_is_irregular_folded_or_open():
    # Three quads around a vertex: it has three edges and all six sides around are open.
    turn = numpy.arange(6) * math.tau / 6
    points = numpy.vstack(((0, 0, 0), numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), 1)))
    quads = numpy.array([(0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 1)])

    assert flaws(points, quads) == 7


def test_thinned_out_changes_only_the_new_quads_and_those_beside_them():
    points, quads = sheet(20, 20)
    right = points[:, 0] > 0.8
    order = numpy.concatenate((numpy.flatnonzero(~right), numpy.flatnonzero(right)))
    names = numpy.argsort(order)
    first, points, quads = int((~right).sum()), points[order], names[quads]

    placed, fewer = thinned_out(points, quads, first, 200, walls(points, quads))

    left = {tuple(point) for point in placed.tolist()}
    assert {tuple(point) for point in points[points[:, 0] < 0.6].tolist()} <= left
    assert 200 < len(fewer) < 400
