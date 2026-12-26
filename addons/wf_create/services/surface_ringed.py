# Rows that go around a corner which ends in the middle of the mesh, and close there: they hold the
# corner and add nothing to the rest.
from dataclasses import replace

import numpy

from .polylines import point_tree
from .surface_grid import Grid, lengths_of
from .surface_support import NARROW, Supported
from .surface_topology import connected_labels, vertex_sum

# The fewest quads along a corner for a ring around it, and against the root of all there are.
_FEWEST, _LONG = 6, 0.2
# The share of the quads that may go in rings.
_SHARE = 0.12
# In quads: how wide the ones beside a corner have to be, and how far a ring stays from where the
# quads turned over.
_WIDE, _CLEAR = 0.6, 3.0
# How far from the outline the new row is, as a share of the way to the next one.
_INSET = 1 - 1.2 * NARROW
_SMOOTH_ROUNDS = 40


def ringed(
    mesh: Supported, worth: dict[int, float], most: int, crowded: numpy.ndarray
) -> Supported:
    # `worth` is how much each line deserves rings, and `crowded` where the quads have no room.
    points, quads = mesh.points, mesh.quads
    grid = Grid.of(quads, len(points))
    lengths = lengths_of(points, grid)
    side = float(numpy.median(lengths))
    across = numpy.roll(grid.edge, -1, axis=1), numpy.roll(grid.edge, 1, axis=1)
    wide = (lengths[across[0]] + lengths[across[1]]) / 2 > _WIDE * side
    free = _away_from(points[quads].mean(axis=1), crowded, _CLEAR * side)
    room = min(most - len(quads), round(_SHARE * most))
    fewest = max(_FEWEST, _LONG * len(quads) ** 0.5)
    chosen = numpy.zeros(len(quads), dtype=bool)
    rows = [row for row in mesh.rows if row.line in worth and len(row.vertices) > fewest]
    for row in sorted(rows, key=lambda row: -worth[row.line] * len(row.vertices)):
        along = numpy.sort(numpy.stack((row.vertices[:-1], row.vertices[1:]), axis=1), axis=1)
        on = numpy.isin((grid.pairs @ (len(points), 1))[grid.edge], along @ (len(points), 1))
        beside = (on & wide).any(axis=1) & free
        after = _without_notches(grid, chosen | beside)
        if beside.sum() >= _FEWEST and _outline(grid, after).sum() <= room:
            chosen = after
    chosen = _large(grid, chosen, 2 * fewest)
    return _inset(mesh, grid, chosen) if chosen.any() else mesh


def _away_from(places: numpy.ndarray, others: numpy.ndarray, reach: float) -> numpy.ndarray:
    if not len(others):
        return numpy.ones(len(places), dtype=bool)
    tree = point_tree(others)
    return numpy.array([tree.find(place)[2] > reach for place in places.tolist()])


def _outline(grid: Grid, chosen: numpy.ndarray) -> numpy.ndarray:
    # The edges with a chosen quad on one side and another one on the other.
    inside = numpy.bincount(grid.edge[chosen].ravel(), minlength=len(grid.pairs))
    return (inside == 1) & (grid.uses == 2)


def _large(grid: Grid, chosen: numpy.ndarray, least: float) -> numpy.ndarray:
    side = numpy.flatnonzero(grid.across >= 0)
    pairs = numpy.stack((side // 4, grid.across[side] // 4), axis=1)
    pairs = pairs[chosen[pairs].all(axis=1)]
    part = connected_labels(len(chosen), pairs[:, 0], pairs[:, 1])
    return chosen & (numpy.bincount(part, chosen, len(chosen)) >= least)[part]


def _without_notches(grid: Grid, chosen: numpy.ndarray) -> numpy.ndarray:
    # Nor places where the outline touches itself at a corner. Nothing where they do not end.
    chosen = chosen.copy()
    most = numpy.where(grid.border, 1, 2)
    for _ in range(_SMOOTH_ROUNDS):
        outline = _outline(grid, chosen)
        beside = numpy.bincount(grid.edge[chosen].ravel(), minlength=len(grid.pairs))[grid.edge] > 0
        notch = ~chosen & ((beside[:, 0] & beside[:, 2]) | (beside[:, 1] & beside[:, 3]))
        turns = numpy.bincount(grid.pairs[outline].ravel(), minlength=len(grid.valence))
        pinched = (turns > most)[grid.quads].any(axis=1) & ~chosen
        if not notch.any() and not (turns > most).any():
            return chosen
        chosen |= notch | pinched
    return numpy.zeros_like(chosen)


def _inset(mesh: Supported, grid: Grid, chosen: numpy.ndarray) -> Supported:
    points, quads, count = mesh.points, mesh.quads, len(mesh.points)
    outline = _outline(grid, chosen)
    rim = numpy.unique(grid.pairs[outline])
    inner = numpy.full(count, -1)
    inner[rim] = count + numpy.arange(len(rim))
    added = points[rim] + _INSET * (_inwards(points, grid, chosen, outline)[rim] - points[rim])
    faces = quads.copy()
    faces[chosen] = numpy.where(inner[quads[chosen]] >= 0, inner[quads[chosen]], quads[chosen])
    around = []
    for corner in range(4):
        some = chosen & outline[grid.edge[:, corner]]
        a, b = quads[some, corner], quads[some, (corner + 1) % 4]
        around.append(numpy.stack((a, b, inner[b], inner[a]), axis=1))
    turns = numpy.bincount(grid.pairs[outline].ravel(), minlength=count)
    on = mesh.seam.on[rim] & (turns[rim] == 1)[:, None]
    return replace(
        mesh,
        points=numpy.concatenate((points, added)),
        quads=numpy.concatenate((faces, *around)),
        seam=replace(mesh.seam, on=numpy.concatenate((mesh.seam.on, on))),
    )


def _inwards(
    points: numpy.ndarray, grid: Grid, chosen: numpy.ndarray, outline: numpy.ndarray
) -> numpy.ndarray:
    # For each vertex of the outline the ones next to it inside, or the one across the quad where
    # the outline turns.
    count = len(points)
    within = numpy.unique(grid.edge[chosen])
    within = grid.pairs[within[~outline[within]]]
    within = numpy.concatenate((within, within[:, ::-1]))
    inside = grid.quads[chosen]
    corners = numpy.stack((inside.ravel(), numpy.roll(inside, 2, axis=1).ravel()), axis=1)
    alone = numpy.bincount(within[:, 0], minlength=count)[corners[:, 0]] == 0
    start, end = numpy.concatenate((within, corners[alone])).T
    met = numpy.maximum(numpy.bincount(start, minlength=count), 1)
    return vertex_sum(count, start, points[end]) / met[:, None]
