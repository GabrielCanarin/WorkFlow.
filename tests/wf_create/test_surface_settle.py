import numpy
import pytest
from quad_sheets import quad_sheet, walls_of

from wf_create.services.polylines import Line
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_settle import settled
from wf_create.services.surface_topology import surface_edges

pytestmark = pytest.mark.blender


def held(points):
    return points


def corner(x: float) -> Line:
    return Line(numpy.array([(x, 0.0, 0.0), (x, 20.0, 0.0)]))


def shaken(points, quads, much=0.25):
    border = numpy.unique(surface_edges(quads).border)
    shift = numpy.random.default_rng(1).uniform(-much, much, points.shape) * (1, 1, 0)
    shift[border] = 0
    return points + shift


def test_settled_puts_the_closest_row_on_a_corner():
    points, quads = quad_sheet(20, 20)

    laid = settled(points, quads, [corner(10.4)], walls_of(points, quads), held)

    inside = (points[:, 0] == 10) & (points[:, 1] > 0) & (points[:, 1] < 20)
    assert laid[inside, 0] == pytest.approx(10.4, abs=0.01)
    assert not folded_vertices(laid, quads).any()


def test_settled_without_corners_straightens_the_rows():
    flat, quads = quad_sheet(20, 20)
    points = shaken(flat, quads)

    laid = settled(points, quads, [], walls_of(flat, quads), held)

    assert numpy.abs(laid - flat).max() < 0.3 * numpy.abs(points - flat).max()


def test_settled_moves_no_border():
    flat, quads = quad_sheet(12, 12)
    border = numpy.unique(surface_edges(quads).border)

    laid = settled(shaken(flat, quads), quads, [], walls_of(flat, quads), held)

    assert (laid[border] == flat[border]).all()


def test_settled_keeps_an_edge_of_the_shape_no_row_was_matched_to():
    points, quads = quad_sheet(12, 12)
    # Folded square along the row at 6, whose vertices are shaken along the fold only.
    fold = numpy.where(points[:, 0] > 6, points[:, 0] - 6, 0)
    bent = numpy.stack((numpy.minimum(points[:, 0], 6), points[:, 1], -fold), axis=1)

    laid = settled(bent, quads, [], walls_of(bent, quads), held)

    on_fold = points[:, 0] == 6
    assert laid[on_fold][:, [0, 2]] == pytest.approx(bent[on_fold][:, [0, 2]], abs=1e-6)


def test_settled_leaves_one_row_free_where_two_corners_come_together():
    points, quads = quad_sheet(20, 20)

    laid = settled(points, quads, [corner(9.45), corner(9.55)], walls_of(points, quads), held)

    widths = numpy.diff(laid[points[:, 1] == 10, 0])
    assert widths.min() > 0.3


def test_settled_opens_the_quads_that_were_folded():
    points, quads = quad_sheet(12, 12)
    points[6 * 13 + 6, 0] += 1.4

    laid = settled(points, quads, [], walls_of(*quad_sheet(12, 12)), held)

    assert folded_vertices(points, quads).any()
    assert not folded_vertices(laid, quads).any()


def test_settled_does_not_push_a_wall_through_the_one_beside_it():
    # The upper sheet stays, and the line that calls the one under it runs above both.
    upper, quads = quad_sheet(12, 12)
    under, turned = upper - (0, 0, 0.2), quads[:, ::-1]
    faces = numpy.concatenate((quads, turned + len(upper)))
    beyond = Line(numpy.array([(6.0, 0, 0.1), (6.0, 12, 0.1)]))

    def hold(points):
        return numpy.concatenate((upper, points[len(upper) :]))

    laid = settled(
        numpy.concatenate((upper, under)), faces, [beyond], walls_of(under, turned), hold
    )

    assert laid[len(upper) :, 2].max() < 0


def test_settled_leaves_quads_with_nothing_free_as_they_are():
    points, quads = quad_sheet(1, 1)

    assert (settled(points, quads, [], walls_of(points, quads), held) == points).all()


def test_settled_keeps_a_row_the_user_drew_however_it_bends():
    points, quads = quad_sheet(20, 20)
    points[:, 0] += 1.5 * numpy.sin(points[:, 1] * numpy.pi / 10)
    row = points[210:231]

    laid = settled(points, quads, [], walls_of(points, quads), held, [Line(row)])

    assert laid[210:231] == pytest.approx(row, abs=1e-6)
