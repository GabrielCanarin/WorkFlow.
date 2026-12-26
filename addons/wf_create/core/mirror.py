# The planes a mesh is mirrored over. Only the part on one side of every plane is made; the rest is
# its reflection.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

AXES = "XYZ"
# Whether the side kept at first is the negative one: a model in Blender looks towards -Y.
BELOW_AT_FIRST = (False, True, False)
# The share of a mesh that has to match its own reflection for the axis to turn on by itself.
_ALIKE = 0.9
# How much of its surface may differ between the sides of a mesh that is still made as one side
# and its reflection.
_DIFFERENT = 0.15


@dataclass(frozen=True)
class Plane:
    # Across which axis, where along it, and the side that is kept: 1 above, -1 below.
    axis: int
    place: float
    side: int = 1

    def with_spare(self, room: float) -> Self:
        # A little farther out, so that more than the side is kept.
        return replace(self, place=self.place - self.side * room)


def part_quads(target_quads: int, planes: Sequence[Plane]) -> int:
    return max(1, round(target_quads / 2 ** len(planes)))


def mirrors_itself(share: float) -> bool:
    return share >= _ALIKE


def nearly_alike(share: float, different: float) -> bool:
    # `share` of the mesh matches its reflection roughly, and `different` has no counterpart at all.
    return mirrors_itself(share) and different <= _DIFFERENT
