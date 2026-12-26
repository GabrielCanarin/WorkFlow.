# What the steps of a retopology share: how large the quads are, the mirrors and the drawn lines of
# a file, and the whole mesh out of the part that was made.
import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from ..core.quads import quad_size
from .polylines import Line
from .step_files import Saved, lines_of, paint_on
from .surface_drawn import on_the_side, small_rings
from .surface_fit import without_crumbs
from .surface_gaps import filled
from .surface_loops import with_loops, with_mirrored_loops
from .surface_mirror import Seam, joined
from .surface_relief import with_relief
from .surface_smooth import smoothed_quads
from .surface_topology import Surface, face_normals, quad_vertex_normals, triangle_tree

# The points of a mesh and its faces.
Mesh = tuple[numpy.ndarray, numpy.ndarray]


def whole_mesh(  # noqa: PLR0913, PLR0917 - the part and what goes on it
    mesh: Mesh, seam: Seam, clean: Saved, drawn: list[Line], own: list[Line], walls: BVHTree
) -> Mesh:
    # The part with loops inside the small rings the user drew and those of the shape itself, and
    # its reflections. The quads were laid out on the plain shape, and those that are left follow
    # the real one.
    planes = seam.planes
    apart, crossing = on_the_side(drawn, planes)
    points, faces, missed = with_loops(*mesh, apart, walls)
    points, faces, _ = with_loops(points, faces, on_the_side(own, planes)[0], walls)
    seam = seam.reaching(len(points))
    points = with_relief(points, clean["points"], clean["triangles"], clean["detailed"])
    points, faces = joined(seam.hold(points), faces, seam)
    if planes and (missed or crossing):
        # Those that need the quads on both sides of the mirror.
        both = triangle_tree(clean["detailed"], clean["triangles"])
        points, faces = with_mirrored_loops(points, faces, missed + crossing, planes, both)
    return points, faces


def written(original: Saved, base: Saved, mesh: Mesh, output: str) -> None:
    # The last touches on the whole mesh.
    points, faces = filled(*mesh, _whole_surface(base, planes_of(original)))
    points = smoothed_quads(points, faces, float(original["smooth"]))
    painted_on(original, without_crumbs(points, faces), output)


def painted_on(original: Saved, mesh: Mesh, output: str) -> None:
    # What was painted stays on the quads, to be seen and changed there too.
    points, faces = mesh
    paint = paint_on(original, points, quad_vertex_normals(points, faces))
    painted = {} if paint is None else {"paint": paint}
    numpy.savez(output, points=points, quads=faces, **painted)


def _whole_surface(flow: Saved, planes: list[Plane]) -> Surface:
    points, triangles = flow["firm"], flow["triangles"]
    return Surface.of(*joined(points, triangles, Seam.of(points, triangles, planes)))


def planes_of(surface: Saved) -> list[Plane]:
    return [Plane(int(axis), place, int(side)) for axis, place, side in surface["planes"].tolist()]


def side_of(mesh: Mesh, quads: int) -> float:
    # Of each of so many quads over the whole mesh.
    _, areas = face_normals(*mesh)
    return quad_size(float(areas.sum()), quads)


def drawn_lines(original: Saved, planes: list[Plane], quad: float) -> tuple[list[Line], list[Line]]:
    # The small rings the user drew around a place of a wall, and the other lines.
    drawn = lines_of(original, "line")
    if not drawn:
        return [], []
    walls = triangle_tree(original["points"], original["triangles"])
    return small_rings(drawn, planes, walls, quad)
