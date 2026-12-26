# Puts back the quads that left a piece of the surface bare: a vertex that slides along a thin rim
# stays on the surface, and still takes the rim away.
import numpy

from .surface_fit import folded_vertices
from .surface_topology import grown, halves, quad_edges, triangle_tree

# In quads: how far from them the surface is bare, and how much of that it may have been before.
_BARE, _BETTER = 0.25, 0.6
# A wider patch goes back each time.
_ROUNDS, _UNFOLD_ROUNDS = 6, 7


def covering(
    before: numpy.ndarray, after: numpy.ndarray, quads: numpy.ndarray, surface: numpy.ndarray
) -> numpy.ndarray:
    # `surface` are the points the quads have to stay close to.
    edges = quad_edges(quads)
    ends = before[edges]
    side = float(numpy.median(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)))
    had, _ = _away(before, quads, surface)
    folds = folded_vertices(before, quads)
    for rings in range(_ROUNDS):
        far, nearest = _away(after, quads, surface)
        bare = (far > _BARE * side) & (had < _BETTER * far)
        back = folded_vertices(after, quads) & ~folds
        if not bare.any() and not back.any():
            break
        back[quads[numpy.unique(nearest[bare])]] = True
        after = _given_back(before, after, back, edges, rings)
    for rings in range(1, _UNFOLD_ROUNDS + 1):
        # Where what went back met what stayed the quads may have turned over.
        folded = folded_vertices(after, quads) & ~folds
        if not folded.any():
            break
        after = _given_back(before, after, folded, edges, rings)
    return after


def _given_back(
    before: numpy.ndarray,
    after: numpy.ndarray,
    back: numpy.ndarray,
    edges: numpy.ndarray,
    rings: int,
) -> numpy.ndarray:
    for _ in range(rings):
        back = grown(back, edges)
    return numpy.where(back[:, None], before, after)


def _away(
    points: numpy.ndarray, quads: numpy.ndarray, surface: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # How far each point is from the quads, and the one closest to it.
    tree = triangle_tree(points, halves(quads))
    hits = numpy.array([tree.find_nearest(place)[2:] for place in surface.tolist()])
    return hits[:, 1], hits[:, 0].astype(int) % len(quads)
