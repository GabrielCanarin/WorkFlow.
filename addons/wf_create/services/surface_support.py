# Holds the strong corners as an artist does: the rows of quads that run along one are split close
# to it, on both sides. A row is split from end to end, so every vertex keeps as many edges as it
# had, and the quads everywhere else stay large.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy

from .surface_grid import Grid, following, lengths_of, preceding, side_of_quads
from .surface_matched import Row
from .surface_mirror import Seam

# How wide the quads beside a corner are, against the others.
NARROW = 0.34
# A row of quads that is already about as narrow is not split again.
_WIDE = 2.0
# The most a split can still gain in width counts from here.
_THIN = 0.17
# A row of quads is worth it when it runs along corners for this share of its way and so many quads,
# and when it is not so much of the whole mesh.
_ALONG, _FEWEST, _LONGEST = 0.6, 6, 0.12
# How wide the rows beside a split are, from the corner on. Shorter than the second, against the
# others, the first of them comes from a split.
_GRADE, _SPLIT = (0.255, 0.3984, 0.5993, 0.8162), 0.6
# The width goes back to that of the others over these many quads past the end of a corner.
_WIDENING, _OPENING = 12, 0.06


@dataclass(frozen=True)
class Supported:
    points: numpy.ndarray
    quads: numpy.ndarray
    seam: Seam
    # The rows on the corners, with the vertices they got where a split went across them.
    rows: list[Row]
    # The lines sharp enough to be held.
    sharp: frozenset[int]

    @property
    def firm(self) -> list[Row]:
        return [row for row in self.rows if row.line in self.sharp]


def supported(mesh: Supported, most_quads: int) -> Supported:
    # The rows that hold the most of a corner for their length are split first.
    side = side_of_quads(mesh.points, Grid.of(mesh.quads, len(mesh.points)))
    while True:
        grid = Grid.of(mesh.quads, len(mesh.points))
        chosen = _best_row(mesh, grid, side, most_quads)
        if chosen is None:
            return mesh
        mesh = _split(mesh, grid, chosen, side)


def widths(points: numpy.ndarray, mesh: Supported, grid: Grid) -> numpy.ndarray:
    # How long each edge should be against those around it: the rungs of a split row are short, and
    # the ones further on less and less so.
    wanted, edges = numpy.ones(len(grid.pairs)), grid.edge.ravel()
    lengths = lengths_of(points, grid)
    _, starts = rungs(grid, mesh.firm)
    from_corner = starts[edges, (grid.pairs[edges, 1] == grid.start).astype(int)]
    sides = numpy.flatnonzero(from_corner & (lengths[edges] < _SPLIT * numpy.median(lengths)))
    if not len(sides):
        return wanted
    for width in _GRADE:
        wanted[edges[sides]] = numpy.minimum(wanted[edges[sides]], width)
        sides = grid.straight_on[sides]
        sides = sides[sides >= 0]
    return _widening(grid, wanted)


def _widening(grid: Grid, wanted: numpy.ndarray) -> numpy.ndarray:
    # Past the end of a corner, along the same row, back to the width of the others.
    narrow, kept, count = wanted.copy(), wanted < 1, len(wanted)
    first, second = grid.edge[:, :2].T.ravel(), grid.edge[:, 2:].T.ravel()
    beside = numpy.bincount(first, minlength=count) + numpy.bincount(second, minlength=count)
    for _ in range(_WIDENING):
        around = numpy.bincount(first, wanted[second], count)
        around += numpy.bincount(second, wanted[first], count)
        wanted = (wanted + around / beside) / 2
        wanted += _OPENING * (1 - wanted)
        wanted[kept] = numpy.minimum(wanted, narrow)[kept]
    return wanted


def rungs(grid: Grid, rows: Sequence[Row]) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The edges that go from a corner across the quads beside it, and which of their ends are on it.
    count = len(grid.valence)
    along = [numpy.stack((row.vertices[:-1], row.vertices[1:]), axis=1) for row in rows]
    ends = numpy.sort(numpy.concatenate([numpy.zeros((0, 2), dtype=int), *along]), axis=1)
    on_corner = numpy.isin(grid.pairs @ (count, 1), ends @ (count, 1))
    sides = numpy.flatnonzero(on_corner[grid.edge.ravel()])
    starts = numpy.zeros((len(grid.pairs), 2), dtype=bool)
    edges = grid.edge.ravel()
    for beside, corner in ((following, grid.end), (preceding, grid.start)):
        rung = edges[beside(sides)]
        starts[rung, (grid.pairs[rung, 1] == corner[sides]).astype(int)] = True
    return starts.any(axis=1), starts


def _best_row(mesh: Supported, grid: Grid, side: float, most_quads: int) -> int | None:
    across, _ = rungs(grid, mesh.firm)
    lengths = lengths_of(mesh.points, grid)
    held, whole = (numpy.bincount(grid.row[each]) for each in (across, slice(None)))
    best, most = None, 0.0
    for row in numpy.flatnonzero(held >= _FEWEST).tolist():
        wide = float(numpy.median(lengths[across & (grid.row == row)])) / side
        share = held[row] / whole[row]
        fits = whole[row] <= min(_LONGEST * most_quads, most_quads - len(mesh.quads))
        if wide < _WIDE * NARROW or share < _ALONG or not fits:
            continue
        worth = share * held[row] ** 0.5 * min(1.0, wide - _THIN)
        if worth > most:
            best, most = row, worth
    return best


def _split(mesh: Supported, grid: Grid, row: int, side: float) -> Supported:
    _, starts = rungs(grid, mesh.firm)
    near = NARROW * side / numpy.maximum(lengths_of(mesh.points, grid), 1e-20)
    near = numpy.minimum(near, 0.5)
    shares = numpy.where(starts[:, 0], near, numpy.where(starts[:, 1], 1 - near, 0.5))
    return split_at(mesh, grid, row, shares)


def split_at(mesh: Supported, grid: Grid, row: int, shares: numpy.ndarray) -> Supported:
    # Each rung of the row gets a vertex at that share of the way from its first end to its second.
    points, cut = mesh.points, grid.row == row
    share = shares[cut, None]
    first, second = grid.pairs[cut].T
    added = points[first] * (1 - share) + points[second] * share
    names = numpy.full(len(cut), -1)
    names[cut] = len(points) + numpy.arange(len(added))
    quads, crossed = _divided(mesh.quads, names[grid.edge])
    # Where the row crosses itself.
    middles = numpy.concatenate((points, added))[crossed].mean(axis=1)
    on = numpy.concatenate((mesh.seam.on, mesh.seam.on[first] & mesh.seam.on[second]))
    count = len(points)
    between = dict(zip((grid.pairs[cut] @ (count, 1)).tolist(), names[cut].tolist(), strict=True))
    return Supported(
        numpy.concatenate((points, added, middles)),
        quads,
        replace(mesh.seam, on=on).reaching(len(points) + len(added) + len(middles)),
        [Row(each.line, _with_crossings(each.vertices, between, count)) for each in mesh.rows],
        mesh.sharp,
    )


def _divided(quads: numpy.ndarray, middle: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `middle` is the new vertex on each side of each quad, or -1. Also the four around the vertex
    # in the middle of the quads split both ways, which come after all the others.
    one_way, other_way = middle[:, 0] >= 0, middle[:, 1] >= 0
    pieces = [quads[~one_way & ~other_way]]
    for turn, split in ((0, one_way & ~other_way), (1, other_way & ~one_way)):
        a, b, c, d = numpy.roll(quads[split], -turn, axis=1).T
        ab, _, cd, _ = numpy.roll(middle[split], -turn, axis=1).T
        pieces += [numpy.stack(each, axis=1) for each in ((a, ab, cd, d), (ab, b, c, cd))]
    both = one_way & other_way
    around = middle[both]
    center = max(quads.max(initial=-1), middle.max(initial=-1)) + 1 + numpy.arange(len(around))
    for corner in range(4):
        before, after = around[:, corner - 1], around[:, corner]
        pieces.append(numpy.stack((quads[both, corner], after, center, before), axis=1))
    return numpy.concatenate(pieces), around


def _with_crossings(vertices: list[int], between: dict[int, int], count: int) -> list[int]:
    found = vertices[:1]
    for before, after in pairwise(vertices):
        key = min(before, after) * count + max(before, after)
        found += [between[key], after] if key in between else [after]
    return found
