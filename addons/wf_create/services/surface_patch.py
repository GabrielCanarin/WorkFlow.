# Where the two sides of a shape differ: takes the reflected quads out and cuts the same part out of
# the real surface, with the openings that are left as its exact border.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from .polylines import point_tree
from .surface_even import calmed
from .surface_flow import nearest_facing
from .surface_gaps import border_loops
from .surface_rim import dense_loop, monotonic, on_loop, places_at
from .surface_topology import (
    Surface,
    connected_labels,
    halves,
    quad_edges,
    surface_edges,
    triangle_tree,
)

# A border drawn through a quad with this many sides open is squared off, so that the rows beside it
# stay whole, unless the part would grow this many times.
_MOST_OPEN, _MOST_GROWTH, _SQUARED = 3, 2.2, 40
# In quads: the longest edge of the triangles beside the opening, and how far from it.
_FINE, _BESIDE = 0.3, 1.0
_SPLITS = 3
# In quads: how far the real surface may be from the quads that stay and still be under them, and
# how close to the opening it counts as inside. As a cosine, which side of a wall it is on.
_UNDER, _AT_THE_RIM, _SAME_SIDE = 0.8, 1e-3, 0.2
# In quads: how much nearer the quads taken out have to be than those that stay.
_CLEARLY = 0.1
# In quads: the way around the largest hole of the surface itself that is closed.
_TINY = 8.0
# In quads: how far from the quads taken out the real surface still counts.
_REACH = 4.0
# In quads: how far the outline of the part may be from the opening it has to fill.
_OUTLINE = 3.0
# In quads: how far the outline may stray from the rim, and how many triangles it is taken back.
_STRAY, _TAKEN_BACK = 1.5, 20
# In quads: how far from the outline the triangles are evened out, and for each quad it was moved.
_EVEN, _FARTHER = 0.6, 1.5


@dataclass(frozen=True)
class Given:
    # The size of a quad, the vertices of the real surface without a counterpart on the other side,
    # and the loops around the quads that were taken out.
    quad: float
    apart: numpy.ndarray
    openings: Sequence[numpy.ndarray]


@dataclass(frozen=True)
class Patch:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # The openings of the quads it fills.
    openings: tuple[numpy.ndarray, ...]


def taken_out(quads: numpy.ndarray, chosen: numpy.ndarray) -> numpy.ndarray:
    # The chosen quads and those around them that make the outline run along whole rows and never
    # touch itself.
    beside = _neighbours(quads)
    out, first = chosen.copy(), chosen.sum()
    for _ in range(_SQUARED):
        near = numpy.where(beside >= 0, out[beside], False)
        corner = (near & numpy.roll(near, -1, axis=1)).any(axis=1)
        more = ~out & (corner | (near.sum(axis=1) >= _MOST_OPEN))
        if not more.any() or out.sum() > _MOST_GROWTH * first:
            break
        out |= more
    count = int(quads.max()) + 1
    while not out.all():
        starts = surface_edges(quads[~out]).border.ravel()
        # One border goes through a vertex twice, once in and once out.
        pinched = numpy.bincount(starts, minlength=count) > 2
        if not pinched.any():
            break
        out |= pinched[quads].any(axis=1)
    return out


def _neighbours(quads: numpy.ndarray) -> numpy.ndarray:
    edges = surface_edges(quads)
    beside = numpy.full(quads.shape, -1)
    beside[edges.left, edges.left_corner] = edges.right
    beside[edges.right, edges.right_corner] = edges.left
    return beside


def put_back(
    quads: numpy.ndarray, out: numpy.ndarray, loops: Sequence[numpy.ndarray]
) -> numpy.ndarray:
    # Without the parts of what was taken `out` that go around those loops.
    pairs = quad_edges(quads[out])
    count = int(quads.max()) + 1
    part = connected_labels(count, pairs[:, 0], pairs[:, 1])
    back = numpy.zeros(count, dtype=bool)
    back[part[numpy.concatenate(loops)]] = True
    return out & ~back[part[quads[:, 0]]]


def openings(quads: numpy.ndarray, own: numpy.ndarray) -> list[numpy.ndarray]:
    # The loops around what was taken out, in the order the quads that go there run. `own` tells the
    # vertices that were on a border before.
    loops = [numpy.array(loop) for loop in border_loops(quads)]
    return [loop for loop in loops if own[loop].mean() < 0.5]


def patches(
    points: numpy.ndarray, quads: numpy.ndarray, out: numpy.ndarray, real: Surface, given: Given
) -> tuple[tuple[Patch, ...], tuple[numpy.ndarray, ...]]:
    # The parts of the real surface under the quads taken `out` and nothing else, and the openings
    # that none of them fits.
    quad, loops = given.quad, given.openings
    rims = [points[loop] for loop in loops]
    around = numpy.concatenate((real.points[given.apart], points[quads[out]].reshape(-1, 3)))
    surface = _split_beside(_beside(real, around, quad), rims, quad)
    inside = _uncovered(points, quads, out, surface, rims, given)
    part = connected_labels(len(inside), *_inner_pairs(surface, inside))
    found, left = [], list(range(len(loops)))
    for name in numpy.unique(part[inside]).tolist():
        used, faces = numpy.unique(surface.triangles[inside & (part == name)], return_inverse=True)
        own, faces, mine = surface.points[used], faces.reshape(-1, 3), []
        before = own.copy()
        # The part runs the way of the quads that go there, and its border the way of the rim.
        outlines = [numpy.array(loop)[::-1] for loop in border_loops(faces)]
        for outline in sorted(outlines, key=len, reverse=True):
            index = _matching(own[outline], rims, left, quad)
            if index is not None:
                left.remove(index)
                mine.append(loops[index])
                own[outline] = places_at(rims[index], monotonic(own[outline], rims[index]))
            elif mine and _around(own[outline]) < _TINY * quad:
                own, faces = _with_lid(own, faces, outline)
                before = numpy.concatenate((before, own[-1:]))
        # What is open and fits nothing is the bottom of a crease.
        if len(border_loops(faces)) == len(mine):
            found.append(Patch(_evened(own, faces, before, quad), faces, tuple(mine)))
    return tuple(found), tuple(loops[index] for index in left)


def _beside(surface: Surface, places: numpy.ndarray, quad: float) -> Surface:
    # Only what is near enough to matter, with the same numbers.
    tree = point_tree(places)
    away = numpy.array([tree.find(place)[2] for place in surface.points.tolist()])
    near = (away < _REACH * quad)[surface.triangles].any(axis=1)
    return Surface.of(surface.points, surface.triangles[near])


def _matching(
    outline: numpy.ndarray, rims: Sequence[numpy.ndarray], left: Sequence[int], quad: float
) -> int | None:
    # The rim that goes the same way around, seen from either one.
    away = {
        index: max(on_loop(one, other)[1].max() for one, other in _both(outline, rims[index]))
        for index in left
    }
    best = min(away, key=away.__getitem__, default=None)
    return best if best is not None and away[best] < _OUTLINE * quad else None


def _both(one: numpy.ndarray, other: numpy.ndarray) -> tuple[tuple[numpy.ndarray, ...], ...]:
    return (one, other), (other, one)


def _around(loop: numpy.ndarray) -> float:
    return float(numpy.linalg.norm(loop - numpy.roll(loop, 1, axis=0), axis=1).sum())


def _with_lid(
    points: numpy.ndarray, triangles: numpy.ndarray, loop: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `loop` runs the way of the border, so the triangles that close it turn it over.
    middle = numpy.full(len(loop), len(points))
    lid = numpy.stack((numpy.roll(loop, -1), loop, middle), axis=1)
    points = numpy.concatenate((points, points[loop].mean(axis=0)[None]))
    return points, numpy.concatenate((triangles, lid))


def _split_beside(surface: Surface, rims: Sequence[numpy.ndarray], quad: float) -> Surface:
    if not rims:
        return surface
    near = point_tree(numpy.concatenate([dense_loop(rim, _FINE * quad)[0] for rim in rims]))
    for _ in range(_SPLITS):
        corners = surface.points[surface.triangles]
        longest = numpy.linalg.norm(corners - numpy.roll(corners, 1, axis=1), axis=2).max(axis=1)
        large = numpy.flatnonzero(longest > _FINE * quad)
        away = numpy.array([near.find(p)[2] for p in corners[large].mean(axis=1).tolist()])
        close = large[away < _BESIDE * quad + longest[large]]
        if not len(close):
            break
        surface = _split(surface, close)
    return surface


def _split(surface: Surface, chosen: numpy.ndarray) -> Surface:
    # The chosen triangles in four and those beside them in as many as it takes.
    points, triangles = surface.points, surface.triangles
    pairs = numpy.sort(numpy.stack((triangles, numpy.roll(triangles, -1, axis=1)), axis=2), axis=2)
    ends, side = numpy.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    side = side.reshape(-1, 3)
    cut = numpy.zeros(len(ends), dtype=bool)
    cut[side[chosen]] = True
    middle = numpy.full(len(ends), -1)
    middle[cut] = len(points) + numpy.arange(cut.sum())
    points = numpy.concatenate((points, points[ends[cut]].mean(axis=1)))
    uses = cut[side].sum(axis=1)
    pieces = [triangles[uses == 0]]
    (a, b, c), (ab, bc, ca) = triangles[uses == 3].T, middle[side[uses == 3]].T
    pieces += [numpy.stack(each, axis=1) for each in ((a, ab, ca), (b, bc, ab), (c, ca, bc))]
    pieces.append(numpy.stack((ab, bc, ca), axis=1))
    for turn in range(3):
        corners, sides = numpy.roll(triangles, -turn, axis=1), numpy.roll(side, -turn, axis=1)
        first, second = cut[sides[:, 0]], cut[sides[:, 1]]
        one, two = (uses == 1) & first, (uses == 2) & first & second
        (a, b, c), new = corners[one].T, middle[sides[one, 0]]
        pieces += [numpy.stack((a, new, c), axis=1), numpy.stack((new, b, c), axis=1)]
        (a, b, c), (ab, bc, _) = corners[two].T, middle[sides[two]].T
        pieces += [numpy.stack(each, axis=1) for each in ((ab, b, bc), (a, ab, bc), (a, bc, c))]
    return Surface.of(points, numpy.concatenate(pieces))


def _uncovered(  # noqa: PLR0913, PLR0917 - the quads, those taken out and the surface
    points: numpy.ndarray,
    quads: numpy.ndarray,
    out: numpy.ndarray,
    surface: Surface,
    rims: Sequence[numpy.ndarray],
    given: Given,
) -> numpy.ndarray:
    # The triangles past the rims: there the nearest place of the quads that stay is on the rim
    # itself. In a crease or where the surface stands away from all quads, those taken out have to
    # be nearer.
    quad = given.quad
    places, facing, away = _hits(triangle_tree(points, halves(quads[~out])), surface, quad)
    _, _, other = _hits(triangle_tree(points, halves(quads[out])), surface, quad)
    past = numpy.zeros(len(places), dtype=bool)
    room = _AT_THE_RIM * quad
    for rim in rims:
        near = ((places > rim.min(axis=0) - room) & (places < rim.max(axis=0) + room)).all(axis=1)
        past[near] |= on_loop(places[near], rim)[1] < room
    unsure = (away > _UNDER * quad) | ((facing * surface.normals).sum(axis=1) < _SAME_SIDE)
    apart = numpy.zeros(len(surface.points), dtype=bool)
    apart[: len(given.apart)] = given.apart
    differs = apart[surface.triangles].any(axis=1)
    nearer = differs | (other < away - _CLEARLY * quad)
    inside = _whole_parts(surface, past | (unsure & nearer), quad)
    return _up_to_the_rims(surface, inside, nearer, rims, quad)


def _hits(
    tree: BVHTree, surface: Surface, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # For each triangle, the nearest place of the tree, the way it faces there and how far it is.
    hits = [
        nearest_facing(tree, place, facing, _UNDER * quad)
        for place, facing in zip(surface.middles().tolist(), surface.normals.tolist(), strict=True)
    ]
    return tuple(numpy.array([hit[side] for hit in hits]) for side in (0, 1, 3))


def _whole_parts(surface: Surface, inside: numpy.ndarray, quad: float) -> numpy.ndarray:
    # Without specks on either side.
    for side in (True, False):
        chosen = inside == side
        part = connected_labels(len(inside), *_inner_pairs(surface, chosen))
        areas = numpy.bincount(part, surface.areas * chosen, len(inside))
        small = chosen & (areas < quad**2)[part]
        inside = inside ^ small
    return inside


def _inner_pairs(surface: Surface, chosen: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    left, right = surface.edges.left, surface.edges.right
    both = chosen[left] & chosen[right]
    return left[both], right[both]


def _up_to_the_rims(
    surface: Surface,
    inside: numpy.ndarray,
    nearer: numpy.ndarray,
    rims: Sequence[numpy.ndarray],
    quad: float,
) -> numpy.ndarray:
    # A crease may lead the outline away from the rim: it is taken back from there, or filled in
    # where the quads taken out are `nearer`.
    triangles, away = surface.triangles, numpy.full(len(surface.points), -1.0)
    for _ in range(_TAKEN_BACK):
        inside = _without_pinches(surface, inside)
        outline = numpy.unique(surface_edges(triangles[inside]).border)
        # Those on the border of the surface itself are measured too: they fit no opening.
        new = outline[away[outline] < 0]
        if len(new) and rims:
            far = [on_loop(surface.points[new], rim)[1] for rim in rims]
            away[new] = numpy.min(far, axis=0)
        strays = numpy.zeros(len(away), dtype=bool)
        strays[outline[away[outline] > _STRAY * quad]] = True
        beside = strays[triangles].any(axis=1)
        if not beside.any():
            break
        filled = beside & ~inside & nearer
        back = beside & inside & ~nearer
        if not filled.any() and not back.any():
            back = beside & inside
        inside = (inside | filled) & ~back
    return _whole_parts(surface, inside, quad)


def _without_pinches(surface: Surface, inside: numpy.ndarray) -> numpy.ndarray:
    # An outline that goes twice through a vertex takes in all that is around it.
    triangles = surface.triangles
    while inside.any():
        starts = surface_edges(triangles[inside]).border.ravel()
        pinched = numpy.bincount(starts, minlength=len(surface.points)) > 2
        if not pinched.any():
            break
        inside = inside | pinched[triangles].any(axis=1)
    return inside


def _evened(
    points: numpy.ndarray, triangles: numpy.ndarray, before: numpy.ndarray, quad: float
) -> numpy.ndarray:
    # The triangles beside the outline share the room out again, and more of them where it came
    # from the bottom of a crease.
    pairs = quad_edges(triangles)
    lengths = numpy.linalg.norm(before[pairs[:, 0]] - before[pairs[:, 1]], axis=1)
    border = numpy.unique(surface_edges(triangles).border)
    reach = numpy.zeros(len(points))
    moved = numpy.linalg.norm(points[border] - before[border], axis=1)
    reach[border] = _EVEN * quad + _FARTHER * moved
    while True:
        spread = reach.copy()
        numpy.maximum.at(spread, pairs[:, 0], reach[pairs[:, 1]] - lengths)
        numpy.maximum.at(spread, pairs[:, 1], reach[pairs[:, 0]] - lengths)
        if numpy.array_equal(spread, reach):
            break
        reach = spread
    free = reach > 0
    free[border] = False
    return calmed(points, triangles, free) if free.any() else points
