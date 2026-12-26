# Adds thinner rows of quads beside the strong corners of a finished mesh, and moves the rows that
# run along them onto them. Everything else stays where it is.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import Line, point_tree, resampled, smoothed, tangents
from .surface_follow import worth_of
from .surface_grid import Grid, lengths_of, side_of_quads
from .surface_matched import Row, mesh_of, rows_along
from .surface_mirror import Seam
from .surface_settle import unspoiled
from .surface_support import Supported, rungs, split_at
from .surface_topology import grown, neighbour_mean

# A corner that is worth less than this keeps the quads it has.
_SHARP = 40.0
# In quads: how closely a line is sampled, and how far from it a row may drift and still go on.
_STEP, _DRIFT = 1 / 4, 1.6
# As a cosine: how much a row runs the way of its line, and the share of it that may repeat others.
_ALONG, _REPEATED, _TAKEN = 0.75, 0.5, 0.3
_FEWEST = 4
# The fewest vertices of a row worth quads of its own, and against the root of all the quads.
_HELD, _HELD_SHARE = 6, 0.09
# In quads: from this far a vertex is not pulled to the corner any more. The moves are smoothed
# along the row and spread over so many rings beside it.
_PULLED, _LINE_BLUR, _MOVE_BLUR, _RINGS, _SPREAD = 0.75, 8, 6, 5, 80
# A strip of quads is split when so much of it lies beside corners and it is so wide, in quads, and
# a second time when it is wider.
_BESIDE, _WIDE, _WIDER = 0.5, 0.45, 0.75
# In quads: the share of a strip that may go on past its corners where it is this narrow. Split on
# the blade of a sword, it would crowd the rows of the handle.
_TIGHT, _MOST_TIGHT = 0.7, 0.12
# Past this neither more bend nor more width makes a strip more important.
_MOST_BEND, _MOST_WIDTH = 120.0, 1.2
# In quads: where the splits go, from the corner. In shares of the strip, the farthest they may be
# from it, and the farthest when a strip has a corner on both sides.
_FIRST, _SECOND = 0.25, 0.6
_FIRST_MOST, _SECOND_MOST, _BOTH_MOST = 0.45, 0.72, 0.3
_FADE = 30
# Beside a corner without a split the first rows are so wide, against how wide they were.
_CLOSER, _SHORTEST_RUNG = (0.6, 1.1, 1.15, 1.1), 0.5
_CLOSER_RINGS, _CLOSER_SPREAD, _CLOSER_BLUR = 4, 60, 2


def reinforced(  # noqa: PLR0913, PLR0917 - the quads, the corners and what they lie on
    points: numpy.ndarray,
    quads: numpy.ndarray,
    seam: Seam,
    corners: Sequence[Line],
    bends: Sequence[float],
    walls: BVHTree,
    most_quads: int,
) -> Supported:
    side = side_of_quads(points, Grid.of(quads, len(points)))
    worth = [worth_of(line, bend, side) for line, bend in zip(corners, bends, strict=True)]
    fewest = max(_HELD, _HELD_SHARE * len(quads) ** 0.5)
    found = [row for row in rows_along(points, quads, corners, walls) if worth[row.line] > _SHARP]
    rows = [
        row
        for row in _carried_on(points, quads, found, corners, side)
        if len(row.vertices) >= fewest
    ]
    mesh = Supported(points, quads, seam, rows, frozenset())
    if not rows:
        return mesh
    mesh = replace(mesh, points=_seated(mesh, corners, walls, side))
    for strip, splits in _chosen(mesh, worth, side, fewest, most_quads - len(quads)).items():
        mesh = _divided(mesh, strip, splits, side)
    moved, near = _closer(mesh, side)
    near[len(points) :] = True
    moved[near] = _on(walls, moved[near])
    return replace(mesh, points=unspoiled(mesh.points, mesh.seam.hold(moved), mesh.quads))


def _on(walls: BVHTree, places: numpy.ndarray) -> numpy.ndarray:
    return numpy.array([walls.find_nearest(place)[0] for place in places.tolist()]).reshape(-1, 3)


def _carried_on(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    rows: Sequence[Row],
    corners: Sequence[Line],
    side: float,
) -> list[Row]:
    # A row goes on along its corner where the corner drifts to the next one.
    onward = mesh_of(points, quads).onward
    guides = [_Guide.of(line, side) for line in corners]
    taken: set[int] = set()
    kept = []
    for row in sorted(rows, key=lambda row: -len(row.vertices)):
        guide, vertices = guides[row.line], list(row.vertices)
        own = guide.span(points[vertices])
        if (own & guide.followed).sum() > _REPEATED * own.sum():
            continue
        if vertices[0] != vertices[-1]:
            vertices = guide.carried(points, vertices, onward, taken)
        if len(taken & set(vertices)) > _TAKEN * len(vertices):
            continue
        vertices = [vertex for vertex in vertices if vertex not in taken]
        if len(vertices) < _FEWEST:
            continue
        guide.followed |= guide.span(points[vertices])
        taken |= set(vertices)
        kept.append(Row(row.line, vertices))
    return kept


@dataclass
class _Guide:
    line: Line
    side: float
    ways: numpy.ndarray
    # Which of its samples a row runs along already.
    followed: numpy.ndarray

    @classmethod
    def of(cls, line: Line, side: float) -> "_Guide":
        even = resampled(line, _STEP * side)
        return cls(even, side, tangents(even), numpy.zeros(len(even.points), dtype=bool))

    def __post_init__(self) -> None:
        self._tree = point_tree(self.line.points)

    def span(self, places: numpy.ndarray) -> numpy.ndarray:
        near = [self._tree.find(place)[1] for place in places.tolist()]
        covered = numpy.zeros(len(self.followed), dtype=bool)
        for ends in pairwise(near):
            if max(ends) - min(ends) < len(covered) / 2:
                covered[min(ends) : max(ends) + 1] = True
        return covered

    def carried(
        self,
        points: numpy.ndarray,
        vertices: list[int],
        onward: dict[tuple[int, int], int],
        taken: set[int],
    ) -> list[int]:
        # On from its last vertex, and then from its first.
        for _ in range(2):
            seen = set(vertices)
            while (ahead := onward.get((vertices[-2], vertices[-1]))) is not None:
                if ahead in seen | taken or not self._follows(points, vertices[-1], ahead):
                    break
                vertices.append(ahead)
                seen.add(ahead)
            if ahead == vertices[0] and len(vertices) > 2 * _FEWEST:
                return [*vertices, ahead]
            vertices.reverse()
        return vertices

    def _follows(self, points: numpy.ndarray, here: int, ahead: int) -> bool:
        _, near, away = self._tree.find(points[ahead].tolist())
        edge = points[ahead] - points[here]
        at_end = not self.line.closed and near in {0, len(self.ways) - 1}
        repeated = self.followed[max(0, near - 2) : near + 3].all()
        along = abs(edge @ self.ways[near]) >= _ALONG * numpy.linalg.norm(edge)
        return bool(away <= _DRIFT * self.side and along and not at_end and not repeated)


def _seated(mesh: Supported, corners: Sequence[Line], walls: BVHTree, side: float) -> numpy.ndarray:
    # The rows go to their corners, without the small waves of the line, and what is around them
    # makes room.
    points, pairs = mesh.points, Grid.of(mesh.quads, len(mesh.points)).pairs
    shift, fixed = numpy.zeros_like(points), numpy.zeros(len(points), dtype=bool)
    for row in mesh.rows:
        tree = point_tree(smoothed(resampled(corners[row.line], _STEP * side), _LINE_BLUR).points)
        for vertex in row.vertices:
            place, _, away = tree.find(points[vertex].tolist())
            if away < _PULLED * side:
                pull = 1 - (away / (_PULLED * side)) ** 2
                shift[vertex] = pull * (numpy.array(place) - points[vertex])
                fixed[vertex] = True
        shift[row.vertices] = _evened(shift[row.vertices], row.vertices[0] == row.vertices[-1])
    near = grown(fixed, pairs, _RINGS)
    shift = _spread_out(numpy.where(fixed[:, None], shift, 0), near & ~fixed, pairs, _SPREAD)
    moved = points.copy()
    moved[near] = _on(walls, (points + shift)[near])
    return unspoiled(points, mesh.seam.hold(moved), mesh.quads)


def _evened(shift: numpy.ndarray, closed: bool) -> numpy.ndarray:
    for _ in range(_MOVE_BLUR):
        around = (numpy.roll(shift, 1, axis=0) + numpy.roll(shift, -1, axis=0)) / 2
        if not closed:
            around[[0, -1]] = shift[[0, -1]]
        shift = (shift + around) / 2
    return shift


def _spread_out(
    shift: numpy.ndarray, free: numpy.ndarray, pairs: numpy.ndarray, rounds: int
) -> numpy.ndarray:
    for _ in range(rounds):
        shift = numpy.where(free[:, None], neighbour_mean(shift, pairs), shift)
    return shift


def _chosen(
    mesh: Supported, worth: Sequence[float], side: float, fewest: float, room: int
) -> dict[tuple[int, int], int]:
    # How often each strip of quads is split, by the ends of one of its rungs. Every corner gets a
    # split on each side first, and the second ones go to the strongest.
    grid = Grid.of(mesh.quads, len(mesh.points))
    lengths, (across, _) = lengths_of(mesh.points, grid) / side, rungs(grid, mesh.rows)
    on = numpy.zeros(len(mesh.points))
    for row in mesh.rows:
        on[row.vertices] = worth[row.line]
    held, whole = (
        numpy.bincount(grid.row[each], minlength=int(grid.row.max()) + 1)
        for each in (across, slice(None))
    )
    found = []
    for strip in numpy.flatnonzero(held >= fewest).tolist():
        beside = across & (grid.row == strip)
        wide, share = float(numpy.median(lengths[beside])), held[strip] / whole[strip]
        tight = (lengths[(grid.row == strip) & ~across] < _TIGHT).sum() / whole[strip]
        if wide < _WIDE or share < _BESIDE or tight > _MOST_TIGHT:
            continue
        bend = min(float(on[grid.pairs[beside]].max(axis=1).mean()), _MOST_BEND)
        name = tuple(grid.pairs[numpy.flatnonzero(beside)[0]].tolist())
        gain = bend * share * min(wide, _MOST_WIDTH) * held[strip] ** 0.5
        found.append((gain, int(whole[strip]), name, wide))
    found.sort(reverse=True)
    splits: dict[tuple[int, int], int] = {}
    for second in (False, True):
        for _, quads, name, wide in found:
            if quads <= room and (not second or (name in splits and wide > _WIDER)):
                splits[name] = splits.get(name, 0) + 1
                room -= quads
    return splits


def _divided(mesh: Supported, name: tuple[int, int], splits: int, side: float) -> Supported:
    count = len(mesh.points)
    grid = Grid.of(mesh.quads, count)
    strip = int(grid.row[numpy.flatnonzero((grid.pairs == name).all(axis=1))[0]])
    ladder = _Ladder.of(grid, strip)
    if ladder is None:
        return mesh
    shares = ladder.shares(mesh, grid, splits, side)
    rung = ladder.rungs
    first = numpy.full(len(grid.pairs), 0.5)
    first[rung] = numpy.where(ladder.up, shares[:, 0], 1 - shares[:, 0])
    ends = numpy.where(ladder.up, grid.pairs[rung, 1], grid.pairs[rung, 0])
    mesh = split_at(mesh, grid, strip, first)
    if splits == 1:
        return mesh
    # The new vertices are numbered as the rungs are, and come last on every edge.
    grid = Grid.of(mesh.quads, len(mesh.points))
    keys = ends * len(mesh.points) + count + numpy.arange(len(rung))
    edges = numpy.searchsorted(grid.pairs @ (len(mesh.points), 1), keys)
    second = numpy.full(len(grid.pairs), 0.5)
    known = grid.pairs[numpy.minimum(edges, len(grid.pairs) - 1)] @ (len(mesh.points), 1) == keys
    second[edges[known]] = 1 - ((shares[:, 1] - shares[:, 0]) / (1 - shares[:, 0]))[known]
    return split_at(mesh, grid, int(numpy.bincount(grid.row[edges[known]]).argmax()), second)


@dataclass(frozen=True)
class _Ladder:
    # The rungs of a strip of quads, whether each runs the same way as its edge, and which follow
    # one another.
    rungs: numpy.ndarray
    up: numpy.ndarray
    links: numpy.ndarray

    @classmethod
    def of(cls, grid: Grid, strip: int) -> "_Ladder | None":
        # None when the strip is twisted and has no two sides.
        rung = numpy.flatnonzero(grid.row == strip)
        links, same = [], []
        for one, other in ((0, 2), (1, 3)):
            quad = numpy.flatnonzero(grid.row[grid.edge[:, one]] == strip)
            first, second = grid.edge[quad, one], grid.edge[quad, other]
            links.append(numpy.stack((first, second), axis=1))
            ahead = grid.pairs[first, 0] == grid.quads[quad, one]
            same.append(ahead == (grid.pairs[second, 0] == grid.quads[quad, (one + 3) % 4]))
        links = numpy.searchsorted(rung, numpy.concatenate(links))
        up = _same_way(len(rung), links.tolist(), numpy.concatenate(same).tolist())
        return None if up is None else cls(rung, up, links)

    def shares(self, mesh: Supported, grid: Grid, splits: int, side: float) -> numpy.ndarray:
        # Where each rung is split, from its lower end. Past the end of a corner the splits move
        # apart until they are even.
        _, starts = rungs(grid, mesh.rows)
        low = numpy.where(self.up, starts[self.rungs, 0], starts[self.rungs, 1])
        high = numpy.where(self.up, starts[self.rungs, 1], starts[self.rungs, 0])
        lengths = numpy.maximum(lengths_of(mesh.points, grid)[self.rungs] / side, 1e-9)
        near = numpy.minimum(_FIRST / lengths, _FIRST_MOST)
        far = numpy.minimum(_SECOND / lengths, _SECOND_MOST)
        cases = [low & high, low, high]
        if splits == 1:
            shares = numpy.select(cases, [numpy.full(len(low), 0.5), near, 1 - near], 0.5)[:, None]
        else:
            both = numpy.minimum(_FIRST / lengths, _BOTH_MOST)
            first = numpy.select(cases, [both, near, 1 - far], 1 / 3)
            second = numpy.select(cases, [1 - both, far, 1 - near], 2 / 3)
            shares = numpy.stack((first, second), axis=1)
        for _ in range(_FADE):
            faded = (shares + neighbour_mean(shares, self.links)) / 2
            shares = numpy.where((low | high)[:, None], shares, faded)
        return (shares + neighbour_mean(shares, self.links)) / 2


def _same_way(count: int, links: list[list[int]], same: list[bool]) -> numpy.ndarray | None:
    beside: list[list[tuple[int, bool]]] = [[] for _ in range(count)]
    for (one, other), alike in zip(links, same, strict=True):
        beside[one].append((other, alike))
        beside[other].append((one, alike))
    up, waiting = {0: True}, [0]
    while waiting:
        here = waiting.pop()
        for other, alike in beside[here]:
            way = up[here] == alike
            if other not in up:
                up[other] = way
                waiting.append(other)
            elif up[other] != way:
                return None
    return numpy.array([up[rung] for rung in range(count)])


def _closer(mesh: Supported, side: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where a corner has no split beside it the first rows only come closer. Also the vertices that
    # moved.
    points, count = mesh.points, len(mesh.points)
    grid = Grid.of(mesh.quads, count)
    lengths, (_, starts) = lengths_of(points, grid), rungs(grid, mesh.rows)
    seated = numpy.zeros(count, dtype=bool)
    seated[[vertex for row in mesh.rows for vertex in row.vertices]] = True
    edges = grid.edge.ravel()
    from_corner = starts[edges, (grid.pairs[edges, 1] == grid.start).astype(int)]
    from_corner &= lengths[edges] >= _SHORTEST_RUNG * side
    total, met = numpy.zeros_like(points), numpy.zeros(count)
    for start in numpy.flatnonzero(from_corner).tolist():
        path = [start]
        while len(path) < len(_CLOSER) and (ahead := int(grid.straight_on[path[-1]])) >= 0:
            path.append(ahead)
        ahead = grid.end[path]
        path = path[: int(numpy.argmax(numpy.append(seated[ahead], True)))]
        if len(path) < len(_CLOSER) - 1:
            continue
        wanted = numpy.cumsum(lengths[edges[path]] * _CLOSER[: len(path)])
        way = Line(numpy.concatenate((points[grid.start[start]][None], points[grid.end[path]])))
        along = numpy.concatenate(([0.0], numpy.cumsum(lengths[edges[path]])))
        places = numpy.stack(
            [numpy.interp(wanted, along, way.points[:, axis]) for axis in range(3)], axis=1
        )
        numpy.add.at(total, grid.end[path], places - points[grid.end[path]])
        numpy.add.at(met, grid.end[path], 1)
    shift = total / numpy.maximum(met, 1)[:, None]
    near = grown(met > 0, grid.pairs, _CLOSER_RINGS)
    shift = _spread_out(shift, near & ~seated & (met == 0), grid.pairs, _CLOSER_SPREAD)
    for _ in range(_CLOSER_BLUR):
        even = (shift + neighbour_mean(shift, grid.pairs)) / 2
        shift = numpy.where((near & ~seated)[:, None], even, shift)
    return points + shift, near
