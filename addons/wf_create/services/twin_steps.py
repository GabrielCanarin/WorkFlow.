# The steps of a retopology only a mesh with two nearly alike sides goes through. One side is made
# and reflected as any mesh with a mirror, over a shape evened out for it; then the other side goes
# to its own surface, and what differs between them gets quads of its own.
from collections.abc import Callable, Sequence

import bpy
import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane, mirrors_itself, nearly_alike
from ..core.quads import quad_size
from .polylines import Line, point_tree, reflected
from .step_files import Saved, lines_of, loaded, paint_on, saved_lines
from .surface_drawn import stretches
from .surface_even import evened
from .surface_fit import fit_quads, split_like, without_crumbs
from .surface_flow import carried_back, design_flow
from .surface_gaps import filled
from .surface_mirror import Seam
from .surface_needs import quads_needed
from .surface_patch import Given, openings, patches, put_back, taken_out
from .surface_prep import reduced
from .surface_sew import border_places, flaws, relaxed, sewn, thinned_out
from .surface_smooth import smoothed_quads
from .surface_topology import (
    Surface,
    face_normals,
    halves,
    quad_edges,
    quad_vertex_normals,
    surface_edges,
    triangle_tree,
)
from .surface_twin import Mesh, brought_over, carried_over, vertex_facing, without_counterpart
from .symmetry import TurnedMatch, turned, upright_match

# The two sides are compared on a copy with so many triangles.
_PLAIN_COPY = 24_000
# The map of the detail is compared at so many places, and may differ this much, from 0 to 1.
_PLACES, _AS_HOT = 2_000, 0.25
# In quads: how far the other side is looked for and how widely its moves are evened out.
_ROUNDS = ((3.0, 4.5), (2.0, 3.2), (1.5, 2.2), (1.2, 1.6), (1.0, 1.2))
# This close to the mirror a vertex belongs to the side that was made.
_ON_PLANE = 1e-6
# In quads: a place of the surface so far from the reflected quads is lost with them.
_LOST = 0.5
# A small part of the shape that is gone, like a nozzle, is worse than the irregular vertices around
# it: so many for each quad.
_LOST_WORTH = 15
# How much of the whole mesh may be lost.
_TOO_MUCH_LOST = 0.03


def compare(dense_quads: int, target_quads: str, clean: str, output: str, *heat: str) -> None:
    given = loaded(clean)
    points, triangles = given["points"], given["triangles"]
    match = upright_match(points, triangles)
    apart, different = numpy.zeros(len(points), dtype=bool), 0.0
    alike = mirrors_itself(match.share) and all(_as_hot(loaded(each), match) for each in heat)
    if alike:
        copy = reduced(turned(points, match.turn), triangles, _PLAIN_COPY, bpy.data.scenes[0])
        surface = Surface.of(*copy)
        # 0 for as many as the shape needs.
        quads = int(target_quads) or quads_needed(*copy, dense_quads, Seam.of(*copy, []))
        quad = quad_size(float(surface.areas.sum()), quads)
        found = without_counterpart(surface, Plane(0, match.place), quad)
        whole = Surface.of(turned(points, match.turn), triangles)
        apart = carried_over(found, surface.points, whole, quad)
        different = float(whole.areas @ apart[triangles].any(axis=1) / whole.areas.sum())
    numpy.savez(
        output,
        alike=alike and nearly_alike(match.share, different),
        turn=match.turn,
        place=match.place,
        apart=apart,
    )


def even(  # noqa: PLR0913, PLR0917 - the side and the files
    _dense_quads: int, side: str, given: str, clean: str, twin: str, new_given: str, new_clean: str
) -> None:
    # The files a mesh with a mirror starts from.
    original, whole, found = map(loaded, (given, clean, twin))
    turn, plane = float(found["turn"]), Plane(0, float(found["place"]), int(side))
    planes = numpy.array([(plane.axis, plane.place, plane.side)])
    shape = evened(
        turned(whole["points"], turn),
        turned(whole["detailed"], turn),
        whole["triangles"],
        found["apart"],
        plane,
    )
    share = _area(shape.points, shape.triangles) / _area(whole["points"], whole["triangles"])
    corners = saved_lines("corner", _corners_of(whole, turn, found["apart"]))
    numpy.savez(new_clean, planes=planes, share=share, **vars(shape), **corners)
    for name in ("points", "facing", "line_points"):
        if name in original:
            original[name] = turned(original[name], turn)
    numpy.savez(new_given, **original | {"planes": planes, "smooth": numpy.array(0.0)})


def turn_heat(_dense_quads: int, heat: str, twin: str, output: str) -> None:
    levels = loaded(heat)
    levels["points"] = turned(levels["points"], float(loaded(twin)["turn"]))
    numpy.savez(output, **levels)


def count_flaws(
    _dense_quads: int, side: str, clean: str, twin: str, laid: str, output: str
) -> None:
    # Of the quads of that side and their reflection, once they are on both sides of the real mesh.
    found, made = loaded(twin), loaded(laid)
    points, quads, real = made["points"], made["quads"], _real(clean, found)
    quad = quad_size(_area(points, halves(quads)), len(quads))
    plane = Plane(0, float(found["place"]), int(side))
    # What has no counterpart gets quads of its own whichever side is made.
    shared = ~found["apart"][real.triangles].any(axis=1)
    lost = _lost(
        Surface.of(real.points, real.triangles[shared]),
        _on_own_side(points, quads, plane, real, quad),
        quads,
        quad,
    )
    numpy.save(output, flaws(points, quads) + _LOST_WORTH * lost)


def divide(  # noqa: PLR0913, PLR0917 - the side and the files
    _dense_quads: int,
    side: str,
    clean: str,
    twin: str,
    shape: str,
    fitted: str,
    output: str,
    *whole: str,
) -> None:
    # The reflected quads on the real surface, those over what differs, and the parts of the surface
    # that are open without them.
    found, even_shape, laid = map(loaded, (twin, shape, fitted))
    plane, real = Plane(0, float(found["place"]), int(side)), _real(clean, found)
    points, quads = laid["points"], laid["quads"]
    quad = quad_size(_area(points, halves(quads)), len(quads))
    walls = triangle_tree(even_shape["detailed"], even_shape["triangles"])
    hits = [walls.find_nearest(place)[2] for place in points[quads].mean(axis=1).tolist()]
    chosen = even_shape["closing"][hits]
    points = _on_own_side(points, quads, plane, real, quad)
    out, parts = taken_out(quads, chosen), ()
    own = numpy.zeros(len(points), dtype=bool)
    own[surface_edges(quads).border] = True
    while out.any():
        given = Given(quad, found["apart"], openings(quads[~out], own))
        parts, unfit = patches(points, quads, out, real, given)
        if not unfit:
            break
        out, parts = put_back(quads, out, unfit), ()
    files, part_of = {}, numpy.full(len(quads), -1)
    for index, part in enumerate(parts):
        if part.openings:
            part_of[out & ~put_back(quads, out, part.openings)] = index
        around = numpy.concatenate((*part.openings, numpy.zeros(0, dtype=numpy.int64)))
        surface = Surface.of(part.points, part.triangles)
        files |= {
            f"points{index}": part.points,
            f"triangles{index}": part.triangles,
            f"openings{index}": around,
            f"ends{index}": numpy.cumsum([len(each) for each in part.openings]),
            f"room{index}": float(surface.areas.sum()) / quad**2,
            f"lost{index}": _lost(surface, points, quads, quad),
        }
    numpy.savez(
        output,
        points=points,
        quads=quads,
        part=part_of,
        parts=len(parts),
        quad=quad,
        **files,
    )


def open_part(_quads: int, part: str, divided: str, output: str) -> None:
    given = loaded(divided)
    numpy.savez(output, points=given[f"points{part}"], triangles=given[f"triangles{part}"])


def design_part(quads: int, part: str, output: str) -> None:
    given = loaded(part)
    numpy.savez(output, **vars(design_flow(given["points"], given["triangles"], quads, quads)))


def place_border(  # noqa: PLR0913, PLR0917 - the part and the files
    quads: int, part: str, divided: str, flow: str, traced: str, output: str
) -> None:
    # Where along its openings each vertex of the traced part goes.
    given, laid, mesh = map(loaded, (divided, flow, traced))
    surface = Surface.of(laid["firm"], laid["triangles"])
    facing = vertex_facing(Surface.of(mesh["points"], mesh["triangles"]))
    points = carried_back(mesh["points"], facing, surface, laid["soft"], quads)
    rims = [given["points"][opening] for opening in _openings(given, part)]
    numpy.save(output, border_places(points, mesh["corners"], mesh["triangles"], rims))


def fill_part(  # noqa: PLR0913, PLR0917 - the part and the files
    quads: int, clean: str, twin: str, part: str, divided: str, flow: str, placed: str, output: str
) -> None:
    # The quads of the engine in the opening they are for, on the vertices of the mesh around it.
    laid, base, made = map(loaded, (divided, flow, placed))
    walls, whole = _real(clean, loaded(twin)).tree(), (laid["points"], laid["quads"])
    points, faces = made["points"], made["quads"]
    facing, surface = (
        quad_vertex_normals(points, faces),
        Surface.of(base["firm"], base["triangles"]),
    )
    points = carried_back(points, facing, surface, base["soft"], quads)
    filling = sewn(points, faces, laid["points"], _openings(laid, part), walls)
    if filling is None:
        raise ValueError("The quads do not fit where the two sides of the mesh differ.")
    # How many more than the reflected quads have.
    more = flaws(*_filled(laid, [{"part": int(part), **vars(filling)}], walls)) - flaws(*whole)
    numpy.savez(output, part=int(part), flaws=more, **vars(filling))


def sew(
    _dense_quads: int, given: str, clean: str, twin: str, divided: str, output: str, *parts: str
) -> None:
    original, found, laid = map(loaded, (given, twin, divided))
    real = _real(clean, found)
    walls = real.tree()
    points, quads = _filled(laid, [loaded(part) for part in parts], walls)
    points, quads = filled(points, split_like(points, quads, walls), real)
    points = smoothed_quads(points, quads, float(original["smooth"]))
    points, quads = without_crumbs(points, quads)
    quad = float(laid["quad"])
    if _lost(real, points, quads, quad) > _TOO_MUCH_LOST * real.areas.sum() / quad**2:
        raise ValueError("The quads of one side do not fit the other.")
    points = turned(points, -float(found["turn"]))
    paint = paint_on(original, points, quad_vertex_normals(points, quads))
    painted = {} if paint is None else {"paint": paint}
    numpy.savez(output, points=points, quads=quads, **painted)


TWIN_STEPS: tuple[Callable[..., None], ...] = (
    compare,
    even,
    turn_heat,
    count_flaws,
    divide,
    open_part,
    design_part,
    place_border,
    fill_part,
    sew,
)


def _corners_of(whole: Saved, turn: float, apart: numpy.ndarray) -> list[Line]:
    # On the turned mesh. A corner of what is apart would pull the rows of the surface that closes
    # its place.
    lines = lines_of(whole, "corner")
    if apart.any():
        tree = point_tree(whole["detailed"])
        near = [[tree.find(place)[1] for place in line.points.tolist()] for line in lines]
        lines = [
            part
            for line, places in zip(lines, near, strict=True)
            for part in stretches(line, ~apart[places])
        ]
    return [Line(turned(line.points, turn), line.closed) for line in lines]


def _as_hot(heat: Saved, match: TurnedMatch) -> bool:
    # Both sides ask for quads of the same size.
    points = turned(heat["points"], match.turn)
    tree = point_tree(points)
    some = numpy.arange(0, len(points), max(1, len(points) // _PLACES))
    other = reflected(points[some], Plane(0, match.place))
    near = [tree.find(place)[1] for place in other.tolist()]
    apart = numpy.abs(heat["levels"][near] - heat["levels"][some])
    return bool(apart.mean() < _AS_HOT)


def _lost(surface: Surface, points: numpy.ndarray, quads: numpy.ndarray, quad: float) -> float:
    # How many quads of the surface are far from all of these.
    walls = triangle_tree(points, halves(quads))
    away = [walls.find_nearest(place)[3] for place in surface.middles().tolist()]
    return float(surface.areas @ (numpy.array(away) > _LOST * quad)) / quad**2


def _filled(
    laid: Saved, fillings: Sequence[Saved], walls: BVHTree
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The reflected quads stay where there is no filling.
    points, first = laid["points"], len(laid["points"])
    quads = laid["quads"][~numpy.isin(laid["part"], [int(part["part"]) for part in fillings])]
    for part in fillings:
        # Its own vertices were numbered as if it were the only one.
        shift = len(points) - first
        quads = numpy.concatenate((quads, part["quads"] + shift * (part["quads"] >= first)))
        points = numpy.concatenate((points, part["points"]))
    used, quads = numpy.unique(quads, return_inverse=True)
    points, quads = points[used], quads.reshape(-1, 4)
    if fillings:
        first = int((used < first).sum())
        points = relaxed(points, quads, first, walls, float(laid["quad"]))
        points, quads = thinned_out(points, quads, first, _wanted(laid, fillings), walls)
        points = fit_quads(points, quads, walls)
    return points, quads


def _wanted(laid: Saved, fillings: Sequence[Saved]) -> int:
    # Quads as large in the parts as they are around them.
    names = [int(part["part"]) for part in fillings]
    kept = int((~numpy.isin(laid["part"], names)).sum())
    return kept + round(sum(float(laid[f"room{name}"]) for name in names))


def _on_own_side(
    points: numpy.ndarray, quads: numpy.ndarray, plane: Plane, real: Surface, quad: float
) -> numpy.ndarray:
    # The side that was made stays as it is.
    fixed = plane.side * (points[:, plane.axis] - plane.place) > -_ON_PLANE
    walls = real.tree()
    mesh = Mesh(points, quad_edges(quads), quad_vertex_normals(points, quads))
    moved = brought_over(mesh, walls, quad, rounds=_ROUNDS, fixed=fixed)

    def hold(places: numpy.ndarray) -> numpy.ndarray:
        return numpy.where(fixed[:, None], points, places)

    return hold(fit_quads(moved, quads, walls, hold))


def _area(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    return float(face_normals(points, triangles)[1].sum())


def _openings(divided: Saved, part: str) -> list[numpy.ndarray]:
    # None for a piece of its own.
    ends = divided[f"ends{part}"]
    return numpy.split(divided[f"openings{part}"], ends[:-1]) if len(ends) else []


def _real(clean: str, twin: Saved) -> Surface:
    whole = loaded(clean)
    return Surface.of(turned(whole["detailed"], float(twin["turn"])), whole["triangles"])
