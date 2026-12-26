import math

import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.surface_coarse import FREE, SQUARE, coarsened
from wf_create.services.surface_mirror import Seam, joined
from wf_create.services.surface_topology import counted_edges, quad_edges, triangle_tree

pytestmark = pytest.mark.blender

NO_SEAM = ()


def sheet(across: int, along: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    # From 0 to 1 both ways, flat.
    x, y = numpy.meshgrid(numpy.arange(across + 1), numpy.arange(along + 1), indexing="ij")
    points = numpy.stack((x / across, y / along, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    corner = (numpy.arange(across)[:, None] * (along + 1) + numpy.arange(along)).reshape(-1)
    return points, numpy.stack((corner, corner + along + 1, corner + along + 2, corner + 1), axis=1)


def ring(around: int, across: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    points, quads = sheet(around, across)
    turn, tilt = (points[:, :2] * math.tau).T
    out = 1 + 0.4 * numpy.cos(tilt)
    points = numpy.stack((out * numpy.cos(turn), out * numpy.sin(turn), 0.4 * numpy.sin(tilt)), 1)
    _, first, same = numpy.unique(
        numpy.round(points, 6), axis=0, return_index=True, return_inverse=True
    )
    return points[first], same.reshape(-1)[quads]


def wound_ring(around: int, across: int, climb: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every row that goes across the tube comes back that many rows further along the ring.
    turn, tilt = numpy.meshgrid(numpy.arange(around), numpy.arange(across), indexing="ij")
    turns = (turn + climb * tilt / across) * math.tau / around
    tilts = tilt * math.tau / across
    out = 1 + 0.4 * numpy.cos(tilts)
    points = numpy.stack(
        (out * numpy.cos(turns), out * numpy.sin(turns), 0.4 * numpy.sin(tilts)), axis=2
    )

    def vertex(turn: numpy.ndarray, tilt: numpy.ndarray) -> numpy.ndarray:
        return (turn + climb * (tilt // across)) % around * across + tilt % across

    corners = [(turn, tilt), (turn + 1, tilt), (turn + 1, tilt + 1), (turn, tilt + 1)]
    quads = numpy.stack([vertex(*corner).ravel() for corner in corners], axis=1)
    return points.reshape(-1, 3), quads


def without_seam(points, quads, target, sizes=None):
    seam = Seam.of(points, quads, NO_SEAM)
    return coarsened(points, quads, target, seam, surface=walls(points, quads), sizes=sizes)[:2]


def walls(points, quads):
    return triangle_tree(points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]])))


def test_coarsened_leaves_a_whole_mesh_of_quads_on_the_shape():
    points, quads = without_seam(*ring(80, 40), 700)

    _, uses = counted_edges(quads)
    x, y, z = points.T
    away = numpy.abs(numpy.hypot(numpy.hypot(x, y) - 1, z) - 0.4)
    assert 600 < len(quads) <= 700
    assert quads.shape[1] == 4
    assert (uses == 2).all()
    assert away.max() < 0.02


@pytest.mark.parametrize("climb", [1, 2, -1, -3])
def test_coarsened_cuts_laps_out_of_rows_that_wind(climb):
    # The rows that go around the ring make its tube round and are too few to spare.
    points, quads = without_seam(*wound_ring(200, 12, climb), 800)

    pairs, uses = counted_edges(quads)
    assert 750 < len(quads) <= 800
    assert (uses == 2).all()
    assert (numpy.bincount(pairs.ravel()) == 4).all()
    middles = points[quads].mean(axis=1)
    from_the_tube = numpy.hypot(numpy.hypot(middles[:, 0], middles[:, 1]) - 1, middles[:, 2])
    assert from_the_tube.min() > 0.35


def test_coarsened_keeps_both_edges_of_a_thin_rim():
    # A wall one unit high whose top turns out, and down again after a hundredth.
    points, quads = sheet(40, 40)
    along = numpy.linspace(0, 1, 38).tolist()
    profile = numpy.array([(0, height) for height in along] + [(0.02, 1), (0.02, 0.9), (0.02, 0)])
    place = numpy.rint(points[:, 1] * 40).astype(int)
    points = numpy.column_stack((points[:, 0], profile[place]))

    points, quads = without_seam(points, quads, 200)

    top = points[points[:, 2] > 0.999]
    assert len(quads) <= 200
    assert {round(depth, 3) for depth in top[:, 1].tolist()} == {0.0, 0.02}


def test_coarsened_puts_large_quads_where_it_is_flat():
    points, quads = sheet(60, 60)
    points[:, 2] = 0.1 * numpy.sin(40 * points[:, 0]) * (points[:, 0] > 0.5)

    points, quads = without_seam(points, quads, 900)

    middles = points[quads].mean(axis=1)[:, 0]
    assert (middles > 0.5).sum() > 2 * (middles < 0.5).sum()


def test_coarsened_puts_small_quads_where_they_are_asked_for():
    points, quads = sheet(60, 60)
    sizes = numpy.where(points[:, 0] > 0.5, 0.5, 1.5)

    points, quads = without_seam(points, quads, 900, sizes)

    middles = points[quads].mean(axis=1)[:, 0]
    assert (middles > 0.5).sum() > 2 * (middles < 0.5).sum()


def test_coarsened_keeps_the_seam_on_its_plane():
    points, quads = ring(80, 40)
    inside = points[quads].mean(axis=1)[:, 0] > 0
    used, half = numpy.unique(quads[inside], return_inverse=True)
    points, half = points[used], half.reshape(-1, 4)
    seam = Seam.of(points, half, (Plane(0, 0.0),))

    points, half, seam = coarsened(points, half, 350, seam, surface=walls(points, half))
    points, quads = joined(points, half, seam)

    _, uses = counted_edges(quads)
    assert len(quads) == 2 * len(half) <= 700
    assert (uses == 2).all()


def test_coarsened_rows_go_straight_on_past_the_seam():
    # The rows of the whole sheet lean, so those of one half meet the seam at a slant.
    points, quads = sheet(40, 40)
    points[:, 1] += 0.4 * points[:, 0] * numpy.sin(math.pi * points[:, 1])
    seam = Seam.of(points, quads, (Plane(0, 0.0),))

    points, quads, seam = coarsened(points, quads, 400, seam, surface=walls(points, quads))

    pairs, _ = counted_edges(quads)
    across = seam.on[pairs[:, 0], 0] != seam.on[pairs[:, 1], 0]
    way = numpy.abs(points[pairs[across, 0]] - points[pairs[across, 1]])
    assert (way[:, 1] / way[:, 0]).mean() < 0.12


def test_coarsened_keeps_more_quads_when_the_shape_needs_them():
    points, quads = sheet(40, 40)
    points[:, 2] = 0.3 * numpy.random.default_rng(0).random(len(points))

    _, quads = without_seam(points, quads, 100)

    assert len(quads) > 200


def test_coarsened_leaves_a_mesh_with_few_quads_as_it_is():
    points, quads = ring(20, 10)

    after, same = without_seam(points, quads, 500)

    assert after is points
    assert same is quads


def test_coarsened_keeps_a_row_the_user_asked_for_in_its_line():
    # A row that wavers across a flat sheet, where nothing else holds it.
    points, quads = sheet(40, 40)
    points[:, 1] += 0.05 * numpy.sin(math.tau * points[:, 0]) * numpy.sin(math.pi * points[:, 1])
    row = numpy.arange(41) * 41 + 20
    rows = numpy.stack((row[:-1], row[1:]), axis=1)
    line = points[row]
    seam = Seam.of(points, quads, ())

    def off(rows: numpy.ndarray | None) -> float:
        after, faces, _ = coarsened(
            points, quads, 300, seam, surface=walls(points, quads), rows=rows
        )
        middles = line[4:-4]
        used = after[numpy.unique(faces)]
        apart = numpy.linalg.norm(middles[:, None] - used, axis=2)
        nearest = used[apart.argmin(axis=1)]
        wanted = numpy.interp(nearest[:, 0], line[:, 0], line[:, 1])
        return float(numpy.abs(nearest[:, 1] - wanted).mean())

    assert off(rows) < 0.5 * off(None)


def test_coarsened_keeps_the_held_border_as_it_was():
    points, quads = sheet(20, 20)
    held = points[:, 0] == 0

    placed, fewer, _ = coarsened(
        points, quads, 200, Seam.of(points, quads, NO_SEAM), surface=walls(points, quads), held=held
    )

    left = {tuple(point) for point in placed[numpy.unique(fewer)].tolist()}
    assert len(fewer) < 300
    assert {tuple(point) for point in points[held].tolist()} <= left


def test_coarsened_goes_on_past_quads_without_any_area():
    points, quads = sheet(20, 20)
    points[numpy.unique(quads[(quads == 210).any(axis=1)])] = points[210]

    _, fewer = without_seam(points, quads, 200)

    assert len(fewer) < 300


def test_coarsened_square_keeps_the_quads_shorter_than_free():
    points, quads = sheet(40, 40)
    longest = {}
    for stretch in (FREE, SQUARE):
        placed, fewer, _ = coarsened(
            points,
            quads,
            100,
            Seam.of(points, quads, []),
            surface=walls(points, quads),
            sizes=numpy.where(points[:, 0] < 0.5, 0.4, 1.6),
            stretch=stretch,
        )
        ends = placed[quad_edges(fewer)]
        sides = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        longest[stretch] = sides.max() / numpy.median(sides)

    assert longest[SQUARE] < longest[FREE]
