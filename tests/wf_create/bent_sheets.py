# A sheet of quads folded square along a line, like the edge of a box.
import numpy
from quad_sheets import quad_sheet, walls_of

from wf_create.services.polylines import Line


def bent(points: numpy.ndarray, fold: float) -> numpy.ndarray:
    across = points[:, 0]
    return numpy.stack(
        (numpy.minimum(across, fold), points[:, 1], points[:, 2] - numpy.maximum(across - fold, 0)),
        axis=1,
    )


def bent_sheet(size: int, fold: float):
    # Its quads, which know nothing of the fold when it is not on a row, and the real surface.
    points, quads = quad_sheet(size, size)
    wall, faces = quad_sheet(2, 1)
    wall *= (fold, size, 1)
    wall[-2:, 0] = size
    return bent(points, fold), quads, walls_of(bent(wall, fold), faces)


def fold_line(size: int, fold: float) -> Line:
    return Line(numpy.array([(fold, 0.0, 0.0), (fold, float(size), 0.0)]))
