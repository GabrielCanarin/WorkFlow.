# The steps that hold the strong corners of the shape. The plain quads get thinner rows beside them,
# or others that follow the corners from the start are made on the same plan of the flow, and the
# ones whose rows stay on the longest corners win.
from collections.abc import Callable, Sequence

import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane, part_quads
from .polylines import Line
from .step_files import Saved, lines_of, loaded, saved_lines
from .step_meshes import Mesh, drawn_lines, painted_on, planes_of, side_of, whole_mesh, written
from .surface_align import aligned
from .surface_corners import bend_of, broad_corners, held, nearness, strong_corners
from .surface_cover import covering
from .surface_drawn import drawn_on_part, on_part, rings_apart
from .surface_fit import fit_quads, folded_vertices, split_like
from .surface_flow import carried_back, drawn_rows, row_edges, sizes_at
from .surface_follow import Dense, Follow, worth_of
from .surface_grid import Grid
from .surface_matched import rows_along
from .surface_mirror import Seam, cut, joined, one_side
from .surface_reinforce import reinforced
from .surface_relax import Ground
from .surface_relief import without_relief
from .surface_settle import settled
from .surface_topology import Surface, quad_vertex_normals, triangle_tree

# The corners are read in the side of a quad of so many over the whole mesh, however many are asked
# for.
_READ_IN = 12_000
# In those sides: the relief left out, and how far from a corner the plain shape keeps it whole and
# has none left.
_CALM, _KEPT, _GONE = 0.6, 1.0, 2.2
_ALIGN_ROUNDS = 10
# In quads and in degrees: a corner that leads the eye.
_LONG, _BENDS = 25.0, 35.0
# How long such corners have to be together, against the width of the mesh and all of the corners.
_LEAST, _SHARE = 1.0, 0.15
# They may be shorter by this much: they are calmer.
_AS_LONG = 0.97
# So many points are enough to tell where the surface is left bare.
_SKIN = 10_000


def corners(_dense_quads: int, clean: str, output: str) -> None:
    # The clean mesh again, with the relief left beside its corners.
    given = loaded(clean)
    detailed, triangles = given["detailed"], given["triangles"]
    shape, side = Surface.of(detailed, triangles), side_of((detailed, triangles), _READ_IN)
    strong = strong_corners(shape, side)
    broad = broad_corners(shape, side, strong)
    plain = without_relief(shape, _CALM * side).points
    share = nearness(detailed, strong, side, _KEPT, _GONE)[:, None]
    given["points"] = plain + share * (detailed - plain)
    numpy.savez(output, **given | saved_lines("corner", [*strong, *broad]))


def follow(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    dense_quads: int, given: str, corners: str, flow: str, quads: str, output: str
) -> None:
    # What `fit` does for the plain quads, or nothing at all.
    original, whole, base, placed = map(loaded, (given, corners, flow, quads))
    planes = planes_of(original)
    part = base["firm"], base["triangles"]
    target = int(base["target_quads"])
    side, read_in = side_of(part, target), side_of(part, part_quads(_READ_IN, planes))
    if not _worth_following(whole, side):
        return
    real = triangle_tree(whole["detailed"], whole["triangles"])
    seats = held(on_part(lines_of(whole, "corner"), planes, read_in), real, read_in)
    walls_of_part = cut(whole["points"], whole["triangles"], planes)
    walls = triangle_tree(*walls_of_part)
    skin = walls_of_part[0][:: max(1, len(walls_of_part[0]) // _SKIN)]
    dense_side = side_of(part, dense_quads)
    small, drawn = drawn_lines(original, planes, dense_side)
    rows = [_laid_on(walls, line) for line in drawn_rows(drawn_on_part(drawn, planes), dense_side)]
    ground = Ground(Surface.of(*part), base["directions"], walls, skin, seats)
    worth = [worth_of(line, bend_of(line, real, read_in), side) for line in seats]
    dense = _dense(dense_quads, base, placed, planes, ground, rows)
    made = Follow(dense, ground, rows, worth, target).quads()
    rings = [line for line in lines_of(whole, "corner") if line.closed]
    own = rings_apart(rings, small + drawn, planes, real, dense_side)
    mesh = made.points, split_like(made.points, made.quads, walls)
    written(original, base, whole_mesh(mesh, made.seam, whole, small, own, walls), output)


def reinforce(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    most_quads: int, given: str, clean: str, corners: str, quads: str, output: str
) -> None:
    # The quads again, with thinner rows beside the corners.
    original, plain, whole, made = map(loaded, (given, clean, corners, quads))
    walls = triangle_tree(plain["points"], plain["triangles"])
    seats, bends, _ = _seats(whole)
    mesh, planes = one_side(made["points"], made["quads"], planes_of(original))
    firm = reinforced(
        *mesh, Seam.of(*mesh, planes), seats, bends, walls, part_quads(most_quads, planes)
    )
    painted_on(original, joined(firm.points, firm.quads, firm.seam), output)


def choose(_dense_quads: int, corners: str, plain: str, followed: str, output: str) -> None:
    # Whether the quads that follow the corners keep them in longer rows than the plain ones.
    whole = loaded(corners)
    first, second = ((each["points"], each["quads"]) for each in map(loaded, (plain, followed)))
    seats, bends, walls = _seats(whole)
    long = _long_ones(seats, bends, side_of((whole["points"], whole["triangles"]), len(first[1])))
    if folded_vertices(*second).sum() > folded_vertices(*first).sum():
        numpy.save(output, numpy.array(False))
        return
    numpy.save(output, _unbroken(second, long, walls) >= _AS_LONG * _unbroken(first, long, walls))


CORNER_STEPS: tuple[Callable[..., None], ...] = (corners, follow, reinforce, choose)


def _seats(whole: Saved) -> tuple[list[Line], list[float], BVHTree]:
    side = side_of((whole["points"], whole["triangles"]), _READ_IN)
    real = triangle_tree(whole["detailed"], whole["triangles"])
    seats = held(lines_of(whole, "corner"), real, side)
    return seats, [bend_of(line, real, side) for line in seats], real


def _long_ones(lines: Sequence[Line], bends: Sequence[float], side: float) -> list[Line]:
    return [
        line
        for line, bend in zip(lines, bends, strict=True)
        if line.length > _LONG * side and bend > _BENDS
    ]


def _worth_following(whole: Saved, side: float) -> bool:
    # The corners of hair, feathers and torn cloth are many and short, and no row can keep to them.
    lines, bends, _ = _seats(whole)
    long = sum(line.length for line in _long_ones(lines, bends, side))
    wide = side_of((whole["points"], whole["triangles"]), 1)
    return long >= max(_LEAST * wide, _SHARE * sum(line.length for line in lines))


def _unbroken(mesh: Mesh, lines: Sequence[Line], walls: BVHTree) -> float:
    # The length of the longest row on each line, added up.
    points, quads = mesh
    longest = [0.0] * len(lines)
    for row in rows_along(points, quads, lines, walls):
        steps = numpy.diff(points[row.vertices], axis=0)
        length = float(numpy.linalg.norm(steps, axis=1).sum())
        longest[row.line] = max(longest[row.line], length)
    return sum(longest)


def _dense(  # noqa: PLR0913, PLR0917 - the flow, its quads and what they lie on
    dense_quads: int,
    flow: Saved,
    placed: Saved,
    planes: list[Plane],
    ground: Ground,
    drawn: Sequence[Line],
) -> Dense:
    # The quads of the engine straightened along the plan and back on the surface, with a row on
    # each corner already: those are the last ones to go.
    quads, seam = placed["quads"], Seam.of(placed["points"], placed["quads"], planes)
    fixed = Grid.of(quads, len(placed["points"])).border & ~seam.on.any(axis=1)
    plan = Surface.of(flow["points"], flow["triangles"])
    laid_out = aligned(
        placed["points"], quads, plan, flow["directions"], seam.hold, fixed, _ALIGN_ROUNDS
    )
    facing = quad_vertex_normals(laid_out, quads)
    sizes = sizes_at(laid_out, facing, ground.surface, flow["sizes"], dense_quads)
    points = carried_back(laid_out, facing, ground.surface, flow["soft"], dense_quads)
    seam = Seam.of(laid_out, quads, planes)
    for move in (
        lambda points: fit_quads(points, quads, ground.walls, seam.hold),
        lambda points: settled(points, quads, ground.corners, ground.walls, seam.hold, drawn),
    ):
        points = covering(points, move(points), quads, ground.skin)
    rows = row_edges(laid_out, quads, flow["rows"], flow["row_ways"])
    return Dense(points, quads, seam, sizes, rows)


def _laid_on(walls: BVHTree, line: Line) -> Line:
    places = [walls.find_nearest(place)[0] for place in line.points.tolist()]
    return Line(numpy.array(places), line.closed)
