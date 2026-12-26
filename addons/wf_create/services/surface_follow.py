# Quads that follow the strong corners of the shape: a row sits on each corner, thinner ones run
# beside it or close around it, and all the others stay even and go straight.
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy

from .polylines import Line, point_tree, samples
from .surface_align import aligned
from .surface_coarse import SQUARE, coarsened
from .surface_cover import covering
from .surface_fit import folded_vertices
from .surface_flow import row_edges
from .surface_grid import Grid, side_of_quads
from .surface_matched import Row, rows_along
from .surface_mirror import Seam
from .surface_relax import Ground, relaxed
from .surface_ringed import ringed
from .surface_squares import edge_vertices
from .surface_support import Supported, supported

# In degrees: a corner that turns more is held by thinner rows, and by rings. A line longer than so
# many quads counts for more, up to twice as much, and a short one for less.
_SHARP, _RINGS, _LONG = 40.0, 42.0, 20.0
_MOST_WORTH = 2.0
# The rows beside the corners take their quads from the rest of the mesh: it gets this share of the
# number asked for, and again another one while all of them are not this close to it.
_REST, _FEWER, _MORE, _MOST = 0.92, 0.96, 1.05, 1.02
_TRIES = 2
# The quads are eased a little to see where they turn over, and there the thin rows go.
_DRAFT_ROUNDS, _DRAFTS = 6, 5
_ROUNDS, _PASSES = 16, 3
_ALIGN_ROUNDS = 6
# How closely the drawn lines are sampled, in quads.
_ROW_STEP = 0.5
# In quads: how far from where they turned over a thin row starts again, and the fewest vertices it
# may have.
_CLEAR, _FEWEST = 2.0, 4


@dataclass(frozen=True)
class Dense:
    # The quads of the engine on the surface, how wide each should be against the others and the
    # edges along what the user drew.
    points: numpy.ndarray
    quads: numpy.ndarray
    seam: Seam
    sizes: numpy.ndarray | None
    rows: numpy.ndarray | None


@dataclass
class Follow:
    dense: Dense
    ground: Ground
    # What the user drew, on the walls.
    drawn: Sequence[Line]
    # How much each corner is worth, from `worth_of`.
    worth: Sequence[float]
    target: int
    # Where the quads turned over, and what came of each number of quads.
    _crowded: numpy.ndarray = field(default_factory=lambda: numpy.zeros((0, 3)))
    _laid: dict[int, Supported] = field(default_factory=dict)

    def quads(self) -> Supported:
        share, made = _REST, self._made(_REST)
        for _ in range(_TRIES):
            # What the corners did not need goes back to the rest of the mesh.
            if _FEWER * self.target < len(made.quads) < _MORE * self.target:
                break
            share *= self.target / len(made.quads)
            again = self._made(share)
            if not self._closer(again, made):
                break
            made = again
        for _ in range(_DRAFTS):
            draft = relaxed(made, self.ground, self._kept(made), _DRAFT_ROUNDS)
            over = folded_vertices(draft, made.quads)
            if not over.any():
                break
            self._crowded = numpy.concatenate((self._crowded, draft[over]))
            made = self._made(share)
            if len(made.quads) < _FEWER * self.target:
                more = share * self.target / len(made.quads)
                again = self._made(more)
                if self._closer(again, made):
                    share, made = more, again
        points = relaxed(made, self.ground, self._kept(made), _ROUNDS, _PASSES)
        return replace(made, points=points)

    def _closer(self, one: Supported, other: Supported) -> bool:
        return abs(len(one.quads) - self.target) < abs(len(other.quads) - self.target)

    def _made(self, share: float) -> Supported:
        most = round(_MOST * self.target)
        quads = round(share * self.target)
        if quads not in self._laid:
            self._laid[quads] = self._seated(quads)
        made = supported(self._laid[quads], most)
        rings = {line: worth for line, worth in enumerate(self.worth) if worth > _RINGS}
        around = ringed(made, rings, most, self._crowded)
        if around is not made:
            ground = self.ground
            rows = rows_along(around.points, around.quads, ground.corners, ground.walls)
            made = replace(around, rows=rows)
        return replace(made, rows=_cleared(made, self._crowded)) if len(self._crowded) else made

    def _seated(self, quads: int) -> Supported:
        # Fewer quads, with the rows on the corners there already.
        dense, ground = self.dense, self.ground
        points, faces, seam = coarsened(
            dense.points,
            dense.quads,
            quads,
            dense.seam,
            surface=ground.walls,
            sizes=dense.sizes,
            rows=dense.rows,
            stretch=SQUARE,
        )
        fixed = numpy.zeros(len(points), dtype=bool)
        for some in edge_vertices(points, faces)[:2]:
            fixed[some] = True
        ways = ground.surface, ground.directions
        turned = aligned(points, faces, *ways, seam.hold, fixed, _ALIGN_ROUNDS)
        points = covering(points, turned, faces, ground.skin)
        sharp = frozenset(line for line, worth in enumerate(self.worth) if worth > _SHARP)
        rows = rows_along(points, faces, ground.corners, ground.walls)
        return Supported(points, faces, seam, rows, sharp)

    def _kept(self, made: Supported) -> numpy.ndarray:
        kept = numpy.zeros(len(made.points), dtype=bool)
        if self.drawn:
            step = _ROW_STEP * side_of_quads(made.points, Grid.of(made.quads, len(made.points)))
            kept[row_edges(made.points, made.quads, *samples(self.drawn, step))] = True
        return kept


def worth_of(line: Line, bend: float, quad: float) -> float:
    # A long corner shows more than a short one that turns as much.
    return bend * min(max((line.length / quad / _LONG) ** 0.5, 1), _MOST_WORTH)


def _cleared(made: Supported, crowded: numpy.ndarray) -> list[Row]:
    # Where a row has no room to reach its corner it folds the quads: there it only runs along.
    reach = _CLEAR * side_of_quads(made.points, Grid.of(made.quads, len(made.points)))
    tree, rows = point_tree(crowded), []
    for row in made.rows:
        free = [tree.find(place)[2] > reach for place in made.points[row.vertices].tolist()]
        changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], free, [0]))))
        rows += [
            replace(row, vertices=row.vertices[start:end])
            for start, end in changes.reshape(-1, 2).tolist()
            if end - start >= _FEWEST
        ]
    return rows
