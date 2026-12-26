# How the quads of a mesh hang together: the sides, the one across each, the rows they make and
# the vertices where four quads do not meet.
from dataclasses import dataclass
from functools import cached_property
from typing import Self

import numpy

from .surface_topology import connected_labels


@dataclass(frozen=True)
class Grid:
    # Side `4 * quad + corner` leaves that corner for the next one.
    quads: numpy.ndarray
    # Every edge once, its number on each side of each quad and how many quads it has.
    pairs: numpy.ndarray
    edge: numpy.ndarray
    uses: numpy.ndarray
    # The same edge seen from the other quad, or -1.
    across: numpy.ndarray
    valence: numpy.ndarray
    border: numpy.ndarray

    @classmethod
    def of(cls, quads: numpy.ndarray, count: int) -> Self:
        start, end = quads.ravel(), numpy.roll(quads, -1, axis=1).ravel()
        keys = numpy.minimum(start, end) * count + numpy.maximum(start, end)
        keys, edge, uses = numpy.unique(keys, return_inverse=True, return_counts=True)
        pairs = numpy.stack(numpy.divmod(keys, count), axis=1)
        order = numpy.argsort(edge, kind="stable")
        same = numpy.flatnonzero(edge[order][1:] == edge[order][:-1])
        across = numpy.full(len(start), -1)
        across[order[same]], across[order[same + 1]] = order[same + 1], order[same]
        border = numpy.zeros(count, dtype=bool)
        border[pairs[uses == 1]] = True
        valence = numpy.bincount(pairs.ravel(), minlength=count)
        return cls(quads, pairs, edge.reshape(-1, 4), uses, across, valence, border)

    @cached_property
    def start(self) -> numpy.ndarray:
        return self.quads.ravel()

    @cached_property
    def end(self) -> numpy.ndarray:
        return numpy.roll(self.quads, -1, axis=1).ravel()

    @cached_property
    def extra(self) -> numpy.ndarray:
        # How many edges more than a regular vertex. On a border, or on the seam of a mirror,
        # three are regular.
        return self.valence - numpy.where(self.border, 3, 4)

    @cached_property
    def straight_on(self) -> numpy.ndarray:
        # The side that goes on past the end of each one, or -1 where no single one does.
        beside = self.across[following(numpy.arange(self.quads.size))]
        goes_on = (self.valence[self.end] == 4) & ~self.border[self.end] & (beside >= 0)
        return numpy.where(goes_on, following(beside), -1)

    @cached_property
    def row(self) -> numpy.ndarray:
        # The row of quads each edge is a rung of.
        first = self.edge[:, :2].T.ravel()
        return numpy.unique(
            connected_labels(len(self.pairs), first, self.edge[:, 2:].T.ravel()),
            return_inverse=True,
        )[1]

    @cached_property
    def _around(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        order = numpy.argsort(self.start, kind="stable")
        return order // 4, numpy.searchsorted(
            self.start[order], numpy.arange(len(self.valence) + 1)
        )

    def quads_around(self, vertices: numpy.ndarray) -> numpy.ndarray:
        faces, first = self._around
        return numpy.unique(
            numpy.concatenate([faces[first[vertex] : first[vertex + 1]] for vertex in vertices])
        )


def following(side: numpy.ndarray) -> numpy.ndarray:
    return side - side % 4 + (side + 1) % 4


def preceding(side: numpy.ndarray) -> numpy.ndarray:
    return side - side % 4 + (side + 3) % 4


def lengths_of(points: numpy.ndarray, grid: Grid) -> numpy.ndarray:
    ends = points[grid.pairs]
    return numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)


def side_of_quads(points: numpy.ndarray, grid: Grid) -> float:
    return float(numpy.median(lengths_of(points, grid)))
