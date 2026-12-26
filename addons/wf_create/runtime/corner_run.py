# Holds the strong corners of the shape in the quads that are laid out, in two ways at the same
# time, and keeps the one whose rows stay on them the longest.
import contextlib
from collections.abc import Callable
from concurrent.futures import Future

import numpy

from .beside import Beside
from .programs import ProgramError
from .retopology_part import PartRun

CORNERS = "corners.npz"
PLAIN, FIRM, FOLLOWED = "fitted.npz", "reinforced.npz", "followed.npz"
# How many quads the thinner rows may add to the plain ones, and how many more than asked for the
# mesh may end with.
_ADDED, _MORE = 1.2, 1.02

# Lays the plain quads, with a share of those that were asked for.
Lay = Callable[[float], None]


class CornerRun:
    def __init__(self, run: PartRun, beside: Beside, asked: int | None) -> None:
        self._run, self._beside, self._asked = run, beside, asked

    def read(self) -> None:
        self._read = self._beside.later("corners", 0, "clean.npz", CORNERS)

    def follow(self, side: PartRun, quads: int, name: int | None = None) -> Future[None]:
        # Beside the plain quads, from the same plan. Of a twin, the side that was made has a name.
        if name is not None:
            files = ("surface.npz", CORNERS, "twin.npz", *map(side.file, ("turned.npz", CORNERS)))
            self._beside.later("even", 0, str(name), *files)
        files = ("surface.npz", CORNERS, "flow.npz", "quads.npz", FOLLOWED)
        return self._beside.later("follow", quads, *map(side.file, files))

    def held(self, lay: Lay, follow: Callable[[], None]) -> str:
        # The file of the best quads. `follow` ends the ones that follow the corners, if any do.
        lay(1.0)
        self._read.result()
        count = self._firm()
        # Without them there are still the plain ones.
        with contextlib.suppress(ProgramError):
            follow()
            if self._run.path(FOLLOWED).is_file() and self._follows_better():
                return FOLLOWED
        if self._asked and count > _MORE * self._asked:
            lay(self._asked / count)
            self._firm()
        return FIRM

    def _firm(self) -> int:
        most = round(_ADDED * _count(self._run, PLAIN))
        files = ("surface.npz", "clean.npz", CORNERS, PLAIN, FIRM)
        self._run.step("reinforce", most, *files)
        return _count(self._run, FIRM)

    def _follows_better(self) -> bool:
        self._run.step("choose", 0, CORNERS, FIRM, FOLLOWED, "better.npy")
        return bool(numpy.load(self._run.path("better.npy")))


def _count(run: PartRun, name: str) -> int:
    with numpy.load(run.path(name)) as mesh:
        return len(mesh["quads"])
