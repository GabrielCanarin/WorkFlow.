# Fewer quads from many. The engine makes them alike, so that no detail is missed, and here they
# go where the shape does not need them: large on a plain wall, small along its rims.
from dataclasses import dataclass, replace

import numpy
from mathutils.bvhtree import BVHTree

from .surface_grid import Grid
from .surface_mirror import Seam
from .surface_quadrics import Quadrics
from .surface_reweave import Cloth
from .surface_rows import (
    HOLD,
    Change,
    closed_quads,
    closed_rows,
    cut_laps,
    narrowed_rows,
    turned_edges,
)
from .surface_topology import corner_shape, counted_edges, quad_across, quad_vertex_normals

# What a quad less is worth goes up from the first to the last, against the shape lost for it, on
# a mesh whose quads end up one unit wide. Past the last the shape falls apart, so a mesh that
# needs more quads than asked for keeps them.
_FIRST_WORTH, _GROWTH = 2e-4, 1.6
# This close to the number asked for, a row less would do more harm than good.
_CLOSE = 1.05
# The share of the quads a round must take out for another one to be made at the same worth.
_WORTHWHILE = 0.03
# When the best place folds a quad, places closer to where the vertices were are tried.
_FIRMER = (0.1, 3.0)
_MOST_EDGES = 5
# How far a quad may turn, and the sine of the sharpest corner it may be left with.
_TURN, _SHARP, _SHARPER = 0.2, 0.15, 0.8
_EVEN_ROUNDS, _LAST_ROUNDS, _EVEN_HOLD, _EVEN_STEP = 2, 5, 1.0, 0.5
_UNFOLD_ROUNDS = 5
_NEXT, _LAST = [1, 2, 3, 0], [3, 0, 1, 2]


@dataclass(frozen=True)
class Stretch:
    last_worth: float = 0.4
    # The longest edge, in quads.
    longest: float = 5.0
    # An edge costs its length to the fourth. Weights to the fourth as well give the very sizes
    # asked for, and less than that keeps the rows between large quads and small ones from leaning.
    power: float = 4.0


FREE = Stretch()
# For quads that stay close to squares of one size, where rows are split into thinner ones later.
SQUARE = Stretch(last_worth=2.0, longest=2.6, power=3.5)


def coarsened(  # noqa: PLR0913 - the quads, how many and what guides them
    points: numpy.ndarray,
    quads: numpy.ndarray,
    target_quads: int,
    seam: Seam,
    *,
    surface: BVHTree,
    sizes: numpy.ndarray | None = None,
    rows: numpy.ndarray | None = None,
    held: numpy.ndarray | None = None,
    stretch: Stretch = FREE,
) -> tuple[numpy.ndarray, numpy.ndarray, Seam]:
    # `sizes` is the side wanted at each vertex, where the mean one is 1. `rows` are the edges the
    # user asked for, and `held` the vertices of the border that other quads go on from.
    if held is None and len(quads) <= _CLOSE * target_quads:
        return points, quads, seam
    sheet = _Sheet(points, quads, target_quads, seam, sizes, rows, stretch)
    if held is not None:
        sheet.held = held
    worth = _FIRST_WORTH
    while len(sheet.quads) > target_quads and worth < stretch.last_worth:
        before = len(sheet.quads)
        sheet.thin(worth, target_quads)
        if before - len(sheet.quads) < _WORTHWHILE * before:
            worth *= _GROWTH
    sheet.reweave(surface)
    return sheet.result()


class _Sheet:
    def __init__(  # noqa: PLR0913, PLR0917 - what `coarsened` was given
        self,
        points: numpy.ndarray,
        quads: numpy.ndarray,
        target_quads: int,
        seam: Seam,
        sizes: numpy.ndarray | None,
        rows: numpy.ndarray | None,
        stretch: Stretch,
    ) -> None:
        corners = points[quads]
        area = numpy.linalg.norm(quad_across(corners), axis=1).sum() / 2
        self._unit = float(numpy.sqrt(area / target_quads))
        self.points = points / self._unit
        self.quads = quads.astype(numpy.int64)
        self.seam = replace(
            seam,
            planes=[replace(plane, place=plane.place / self._unit) for plane in seam.planes],
            on=seam.on.copy(),
        )
        self._longest = stretch.longest
        weights = numpy.ones(len(points)) if sizes is None else sizes**-stretch.power
        self.quadrics = Quadrics.of(self.points, self.quads, weights, rows)
        self._names = numpy.arange(len(points))
        self.held = numpy.zeros(len(points), dtype=bool)

    def result(self) -> tuple[numpy.ndarray, numpy.ndarray, Seam]:
        self.grid = Grid.of(self.quads, len(self.points))
        self._even_out(_LAST_ROUNDS)
        used, quads = numpy.unique(self.quads, return_inverse=True)
        planes = [replace(plane, place=plane.place * self._unit) for plane in self.seam.planes]
        seam = Seam(planes, self.seam.on[used])
        return seam.hold(self.points[used] * self._unit), quads.reshape(-1, 4), seam

    def reweave(self, surface: BVHTree) -> None:
        unit = self._unit

        def on_surface(places: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
            hits = [surface.find_nearest(place)[:2] for place in (places * unit).tolist()]
            found, along = numpy.array(hits).reshape(-1, 2, 3).transpose(1, 0, 2)
            return found / unit, along

        cloth = Cloth(self.points, self.quads, self.quadrics, on_surface)
        cloth.reweave()
        self.points = numpy.array(cloth.points)
        self.quads = numpy.array(list(cloth.quads.values()))
        self.seam = self.seam.reaching(len(self.points))
        self._names = numpy.arange(len(self.points))

    def thin(self, worth: float, target_quads: int) -> None:
        # Makes the changes worth their cost, the best first, each away from the others.
        self.grid = Grid.of(self.quads, len(self.points))
        self._even_out(_EVEN_ROUNDS)
        self._normals, sines = corner_shape(self.points[self.quads])
        self._corners = sines.min(axis=1)
        given = self.points, self.grid, self.quadrics, worth
        changes = [
            change
            for find in (closed_rows, cut_laps, narrowed_rows, closed_quads, turned_edges)
            for change in find(*given)
        ]
        changes.sort(key=lambda change: change.gain, reverse=True)
        busy = self.held.copy()
        kept, added, left = numpy.ones(len(self.quads), dtype=bool), [], len(self.quads)
        for change in changes:
            if left <= target_quads:
                break
            vertices = change.vertices
            if busy[vertices].any() or len(numpy.unique(vertices)) != len(vertices):
                continue
            around = self.grid.quads_around(vertices)
            after = self._changed(change, around)
            if after is None:
                continue
            busy[after] = True
            busy[vertices] = True
            kept[around] = False
            added.append(after)
            left += len(after) - len(around)
        if added:
            self.quads = numpy.concatenate((self.quads[kept], *added))

    def _changed(self, change: Change, around: numpy.ndarray) -> numpy.ndarray | None:
        # The quads around it once it is made, or None when it cannot be.
        staying = around[~numpy.isin(around, change.lost)]
        kept, gone, into = change.kept, change.gone, change.into
        self._names[gone] = kept[into]
        after = self._names[numpy.concatenate((self.quads[staying], change.added))]
        self._names[gone] = gone
        on = self.seam.on[kept]
        numpy.logical_or.at(on, into, self.seam.on[gone])
        if not self._holds_together(after, change, on):
            return None
        together, before = self.quadrics.merged(kept, gone, into), self.points[kept]
        for hold in (HOLD, *_FIRMER) if len(kept) else (HOLD,):
            places, _ = together.best_places(change.near, hold)
            self.points[kept] = self._on_seam(places, on)
            if self._well_shaped(after, staying, change):
                self.quadrics.join(kept[into], gone)
                self.seam.on[kept] = on
                return after
        self.points[kept] = before
        return None

    def _on_seam(self, places: numpy.ndarray, on: numpy.ndarray) -> numpy.ndarray:
        for column, plane in enumerate(self.seam.planes):
            places[on[:, column], plane.axis] = plane.place
        return places

    def _holds_together(self, after: numpy.ndarray, change: Change, on: numpy.ndarray) -> bool:
        corners = numpy.sort(after, axis=1)
        if (corners[:, 1:] == corners[:, :-1]).any():
            return False
        if len(set(map(tuple, corners.tolist()))) != len(corners):
            return False
        pairs, uses = counted_edges(after)
        if (uses > 2).any():
            return False
        # An edge across the part from seam to seam would have its reflection on top of it.
        seam = self.seam.on.copy()
        seam[change.kept] = on
        if seam[pairs[uses == 2]].all(axis=1).any():
            return False
        # One fan of quads around each vertex, open only on a border.
        count, moved = len(self.points), numpy.concatenate((change.kept, change.beside))
        edges = numpy.bincount(pairs.ravel(), minlength=count)[moved]
        faces = numpy.bincount(after.ravel(), minlength=count)[moved]
        rim = numpy.bincount(pairs[uses == 1].ravel(), minlength=count)[moved]
        fewest = numpy.where(rim > 0, 2, 3)
        return bool(
            (edges == faces + (rim > 0)).all()
            and (rim <= 2).all()
            and (edges >= fewest).all()
            and (edges <= _MOST_EDGES).all()
        )

    def _well_shaped(self, after: numpy.ndarray, staying: numpy.ndarray, change: Change) -> bool:
        corners = self.points[after]
        if numpy.linalg.norm(corners - corners[:, _LAST], axis=2).max() > self._longest:
            return False
        normals, sines = corner_shape(corners)
        old = len(staying)
        # What was sharp already may stay so.
        allowed = numpy.minimum(_SHARP, _SHARPER * self._corners[staying])[:, None]
        if (sines[:old] < allowed).any() or (sines[old:] < _SHARP).any():
            return False
        if ((normals[:old] * self._normals[staying]).sum(axis=1) < _TURN).any():
            return False
        facing = normals[old:] @ self._normals[change.lost].T
        return len(change.kept) > 0 or bool((facing > 1 - _TURN).all())

    def _even_out(self, rounds: int) -> None:
        # Every vertex between its neighbours, as far as the shape lets it, and never into the
        # surface, or it would shrink. Those on the seam slide along it, so that a row goes straight
        # on into its reflection.
        quads, count, on = self.quads, len(self.points), self.seam.on
        fixed = self.grid.border & ~on.any(axis=1)
        free = numpy.flatnonzero((self.grid.valence > 0) & ~fixed)
        held = self.quadrics.gathered((free,))
        degree = numpy.bincount(quads.ravel(), minlength=count)[free, None]
        for _ in range(rounds):
            corners = self.points[quads]
            beside = corners[:, _LAST] + corners[:, _NEXT]
            total = numpy.stack(
                [
                    numpy.bincount(quads.ravel(), beside[:, :, axis].ravel(), count)
                    for axis in range(3)
                ],
                axis=1,
            )
            here, facing = self.points[free], quad_vertex_normals(self.points, quads)[free]
            middle = total[free] / (2 * degree)
            middle -= ((middle - here) * facing).sum(axis=1)[:, None] * facing
            places, _ = held.best_places(middle, _EVEN_HOLD)
            before = self.points.copy()
            places = here + _EVEN_STEP * (places - here)
            self.points[free] = self._on_seam(places, on[free])
            self._unfold(before)

    def _unfold(self, before: numpy.ndarray) -> None:
        # Puts the corners of the quads that a move made too sharp back where they were.
        allowed = numpy.minimum(_SHARP, corner_shape(before[self.quads])[1].min(axis=1))
        for _ in range(_UNFOLD_ROUNDS):
            sharp = corner_shape(self.points[self.quads])[1].min(axis=1) < allowed
            if not sharp.any():
                return
            corners = self.quads[sharp]
            self.points[corners] = before[corners]
        self.points = before
