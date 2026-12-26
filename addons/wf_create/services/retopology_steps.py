# The steps of a retopology that need the geometry of Blender. Each reads its files, does its work
# and writes a file for the next one. With mirror planes only the part beside them is made, and
# `fit` adds its reflections.
from collections.abc import Callable

import bpy
import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from ..core.quads import input_triangles, plain_triangles
from .corner_steps import CORNER_STEPS
from .step_files import Saved, loaded, paint_on
from .step_meshes import drawn_lines, planes_of, side_of, whole_mesh, written
from .surface_clean import cleaned
from .surface_coarse import coarsened
from .surface_fit import fit_quads, split_like
from .surface_flow import carried_back, design_flow, row_edges, sizes_at
from .surface_gaps import released_sides
from .surface_heat import HeatMap, facing_of, heat_map, on_places, quad_sizes
from .surface_mirror import Seam, cut
from .surface_needs import quads_beside, quads_needed
from .surface_prep import prepare_surface, reduced
from .surface_relief import without_relief
from .surface_topology import Surface, quad_vertex_normals, triangle_tree
from .twin_steps import TWIN_STEPS

# In quads: what is kept past a mirror while the mesh is thinned, which wears its open borders.
_SPARE = 4.0


def clean(dense_quads: int, surface: str, output: str) -> None:
    original, scene = loaded(surface), bpy.data.scenes[0]
    whole = original["points"], original["triangles"]
    quad = side_of(whole, dense_quads)
    points, triangles = cleaned(*whole, quad, scene)
    points, triangles = reduced(points, triangles, plain_triangles(dense_quads), scene)
    plain = without_relief(Surface.of(points, triangles), quad).points
    numpy.savez(
        output, points=plain, triangles=triangles, detailed=points, planes=original["planes"]
    )


def prepare(dense_quads: int, surface: str, output: str) -> None:
    given = loaded(surface)
    whole, planes = (given["points"], given["triangles"]), planes_of(given)
    quad = side_of(whole, dense_quads)
    part = cut(*whole, [plane.with_spare(_SPARE * quad) for plane in planes])
    limit = round(input_triangles(dense_quads) * len(part[1]) / len(whole[1]))
    points, triangles = prepare_surface(*part, quad, bpy.data.scenes[0], limit=limit)
    points, triangles = cut(points, triangles, planes)
    numpy.savez(output, points=points, triangles=triangles)


def heat(_dense_quads: int, surface: str, output: str) -> None:
    given = loaded(surface)
    # The relief counts here: it is what the user asks quads for.
    points = given["detailed" if "detailed" in given else "points"]
    found = heat_map(points, given["triangles"], bpy.data.scenes[0])
    numpy.savez(output, points=found.points, triangles=found.triangles, levels=found.levels)


def show(_dense_quads: int, heat_file: str, places: str, output: str) -> None:
    given = loaded(places)
    shown = on_places(_heat_map(heat_file), given["places"], given["facing"])
    numpy.save(output, shown.astype(numpy.float32))


def design(
    dense_quads: int, target_quads: str, surface: str, rebuilt: str, output: str, *heat: str
) -> None:
    original, base = loaded(surface), loaded(rebuilt)
    points, triangles, planes = base["points"], base["triangles"], planes_of(original)
    # A ring a few quads wide becomes loops at the end: held in the flow, it would only turn the
    # rows around it.
    _, drawn = drawn_lines(original, planes, side_of((points, triangles), dense_quads))
    # 0 for as many as the shape needs.
    asked = int(target_quads)
    target = asked or quads_needed(
        points, triangles, dense_quads, Seam.of(points, triangles, planes)
    )
    sizes = _sizes(base, original, *heat) if heat else None
    flow = design_flow(points, triangles, dense_quads, target, planes, sizes=sizes, drawn=drawn)
    if not asked:
        target = quads_beside(flow.points, triangles, flow.near, dense_quads, target)
    numpy.savez(output, target_quads=target, **vars(flow))


def release(_dense_quads: int, traced: str, flow: str) -> None:
    # Writes over the flow.
    designed, mesh = loaded(flow), loaded(traced)
    designed["sharp"] = released_sides(
        Surface.of(designed["points"], designed["triangles"]),
        designed["sharp"],
        Surface.of(mesh["points"], mesh["triangles"]),
    )
    numpy.savez(flow, **designed)


def fit(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    dense_quads: int, given: str, clean: str, flow: str, quads: str, output: str, share: str = "1"
) -> None:
    # Only a share of the quads the flow was designed for when others are added later.
    original, whole, base, placed = map(loaded, (given, clean, flow, quads))
    base["target_quads"] = numpy.round(base["target_quads"] * float(share))
    planes = planes_of(original)
    walls = triangle_tree(*cut(whole["points"], whole["triangles"], planes))
    points, faces, seam = _fewer_quads(dense_quads, base, placed, planes, walls)
    side = side_of((base["firm"], base["triangles"]), dense_quads)
    small, _ = drawn_lines(original, planes, side)
    mesh = whole_mesh((points, faces), seam, whole, small, [], walls)
    written(original, base, mesh, output)


STEPS: dict[str, Callable[..., None]] = {
    step.__name__: step
    for step in (clean, prepare, heat, show, design, release, fit, *CORNER_STEPS, *TWIN_STEPS)
}


def _fewer_quads(
    dense_quads: int, flow: Saved, placed: Saved, planes: list[Plane], walls: BVHTree
) -> tuple[numpy.ndarray, numpy.ndarray, Seam]:
    # The quads of the engine back on the surface they were laid out for, and only those the shape
    # needs.
    laid_out, faces = placed["points"], placed["quads"]
    surface = Surface.of(flow["firm"], flow["triangles"])
    facing = quad_vertex_normals(laid_out, faces)
    points = carried_back(laid_out, facing, surface, flow["soft"], dense_quads)
    seam = Seam.of(laid_out, faces, planes)
    points = fit_quads(points, faces, walls, seam.hold)
    points, faces, seam = coarsened(
        points,
        faces,
        int(flow["target_quads"]),
        seam,
        surface=walls,
        sizes=sizes_at(points, facing, surface, flow["sizes"], dense_quads),
        rows=row_edges(laid_out, faces, flow["rows"], flow["row_ways"]),
    )
    return points, split_like(points, faces, walls), seam


def _sizes(base: Saved, original: Saved, heat: str, detail: str, relief: str) -> numpy.ndarray:
    points = base["points"]
    facing = facing_of(Surface.of(points, base["triangles"]))
    levels = on_places(_heat_map(heat), points, facing)
    return quad_sizes(levels, float(detail), float(relief), paint_on(original, points, facing))


def _heat_map(path: str) -> HeatMap:
    saved = loaded(path)
    return HeatMap(saved["points"], saved["triangles"], saved["levels"])
