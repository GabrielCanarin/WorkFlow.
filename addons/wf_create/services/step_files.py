# What the steps of a retopology hand on to each other: files with arrays by name.
from collections.abc import Mapping

import numpy

from .heat_paint import sampled_paint
from .polylines import Line

Saved = Mapping[str, numpy.ndarray]


def loaded(path: str) -> dict[str, numpy.ndarray]:
    with numpy.load(path) as saved:
        return dict(saved)


def paint_on(original: Saved, places: numpy.ndarray, facing: numpy.ndarray) -> numpy.ndarray | None:
    # What the user painted on the original, or None.
    if "paint" not in original:
        return None
    painted = (original[name] for name in ("points", "facing", "paint"))
    return sampled_paint(*painted, places, facing)


def saved_lines(name: str, lines: list[Line]) -> Saved:
    return {
        f"{name}_points": numpy.concatenate(
            [numpy.empty((0, 3)), *(line.points for line in lines)]
        ),
        f"{name}_ends": numpy.cumsum([len(line.points) for line in lines], dtype=numpy.int64),
        f"{name}_closed": numpy.array([line.closed for line in lines], dtype=bool),
    }


def lines_of(saved: Saved, name: str) -> list[Line]:
    ends = saved.get(f"{name}_ends", ())
    if not len(ends):
        return []
    parts = numpy.split(saved[f"{name}_points"], ends[:-1])
    return [
        Line(points, bool(closed))
        for points, closed in zip(parts, saved[f"{name}_closed"], strict=True)
    ]
