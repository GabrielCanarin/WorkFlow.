# Edges that each want a way and a length, and the places of the vertices where all of them are the
# least unhappy together.
import numpy

from .surface_topology import vertex_sum

_STEPS = 60


def settled_springs(  # noqa: PLR0913 - the edges and what each vertex holds on to
    points: numpy.ndarray,
    pairs: numpy.ndarray,
    wanted: numpy.ndarray,
    *,
    goal: numpy.ndarray,
    anchor: numpy.ndarray,
    weight: numpy.ndarray | None = None,
    enough: float = 1e-3,
) -> numpy.ndarray:
    # `wanted` goes from the first end of each edge to the second. `anchor` is how hard each vertex
    # is pulled to its `goal`. Conjugate gradients.
    count, (first, second) = len(points), pairs.T
    weight = numpy.ones(len(pairs)) if weight is None else weight
    full = numpy.bincount(pairs.ravel(), numpy.repeat(weight, 2), count) + anchor

    def gathered(ways: numpy.ndarray) -> numpy.ndarray:
        pulls = weight[:, None] * ways
        return vertex_sum(count, second, pulls) - vertex_sum(count, first, pulls)

    def applied(field: numpy.ndarray) -> numpy.ndarray:
        return gathered(field[second] - field[first]) + anchor[:, None] * field

    field = points.copy()
    left_over = gathered(wanted) + anchor[:, None] * goal - applied(field)
    scaled = left_over / full[:, None]
    direction, size = scaled, float((left_over * scaled).sum())
    last = enough**2 * size
    for _ in range(_STEPS):
        if size <= last:
            break
        pushed = applied(direction)
        amount = size / float((direction * pushed).sum())
        field = field + amount * direction
        left_over = left_over - amount * pushed
        scaled = left_over / full[:, None]
        following = float((left_over * scaled).sum())
        direction, size = scaled + following / size * direction, following
    return field
