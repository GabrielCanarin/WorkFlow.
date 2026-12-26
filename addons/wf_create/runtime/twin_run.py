# A mesh whose two sides are nearly alike: both are made, the better one is
# reflected, and the parts that differ get quads of their own.
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy

from ..core.quads import TriangleMesh
from .corner_run import CORNERS, FOLLOWED, PLAIN, CornerRun
from .programs import GeometryWorker, ProgramError
from .retopology_part import PartRun, save_mesh

_FOLDERS = {1: "above", -1: "below"}
# How many quads a part is laid out for, beside the room it takes. Its border fixes most of them,
# and some layouts fit it better than others. Two are tried at once.
_TRIES = ((1.0, 1.2), (1.4, 0.75), (1.8, 0.6))
# So few flaws that no other layout is tried: those of any closed shape, and a share of the quads.
_ANYWHERE, _GOOD = 8, 0.03
_FEWEST = 16
# How many triangles of its surface go under each quad of a part.
_FACES, _FEWEST_FACES = 12, 3_000

# What to tell the user about.
Enter = Callable[[str], None]


@dataclass(frozen=True)
class Twin:
    # The mirror across X, once the mesh is turned so many degrees around Z.
    turn: float
    place: float
    # The vertices without a counterpart on the other side.
    apart: numpy.ndarray
    # The side that was made, once it is known.
    side: int | None = None


@dataclass(frozen=True)
class Asked:
    # The dense quads of the whole mesh, those of one side, and how many of these stay: 0 for as
    # many as the shape needs. Then how much they change size and the relief that counts.
    dense: int
    side: int
    final: int
    sizes: tuple[str, ...]


@dataclass(frozen=True)
class Filling:
    # The quads of a part, sewn into their opening, and what is wrong with them.
    flaws: int
    file: str


def _silent(_message: str) -> None:
    pass


def found_twin(run: PartRun, dense: int, final: int, *heat: str) -> Twin | None:
    # A map of the detail the user made has to be alike on both sides too.
    run.step("compare", dense, str(final), "clean.npz", "twin.npz", *heat)
    with numpy.load(run.path("twin.npz")) as found:
        if not found["alike"]:
            return None
        return Twin(float(found["turn"]), float(found["place"]), found["apart"])


def save_twin(run: PartRun, twin: Twin) -> None:
    numpy.savez(run.path("twin.npz"), turn=twin.turn, place=twin.place, apart=twin.apart)


class TwinRun:
    # The files of the whole mesh are in the folder of `run`. The other worker does what can be done
    # at the same time.
    def __init__(self, run: PartRun, other: GeometryWorker, asked: Asked, enter: Enter) -> None:
        self._run, self._asked, self._enter = run, asked, enter
        self._failed = threading.Event()
        self._second = replace(run, worker=other, cancelled=self._unwanted)

    def made(
        self, twin: Twin, rebuilt: TriangleMesh | None, heat: Future[None] | None
    ) -> tuple[Twin, TriangleMesh]:
        # One side and its reflection, in a folder of their own.
        if twin.side is not None:
            self._reflected(twin.side, self._run, rebuilt, heat)
            return twin, rebuilt
        with ThreadPoolExecutor(1) as beside:
            try:
                return self._calmer_side(twin, heat, beside)
            except BaseException:
                self._failed.set()
                raise

    def held(self, name: int, corners: CornerRun) -> str:
        # Both sides, in a file of the whole mesh.
        side = self._run.inside(_FOLDERS[name])
        following = corners.follow(side, self._asked.side, name)

        def lay(share: float) -> None:
            if share < 1:
                self._fit(side, share)
            self._sewn(side, name, "clean.npz", PLAIN)

        def follow() -> None:
            following.result()
            if side.path(FOLLOWED).is_file():
                self._sewn(side, name, CORNERS, FOLLOWED)

        return corners.held(lay, follow)

    def _unwanted(self) -> bool:
        return self._failed.is_set() or self._run.cancelled()

    def _calmer_side(
        self, twin: Twin, heat: Future[None] | None, beside: ThreadPoolExecutor
    ) -> tuple[Twin, TriangleMesh]:
        # The one with the fewest flaws once it is made, or the only one the engine can make.
        waiting = beside.submit(self._tried, -1, self._second, heat)
        above = self._tried(1, self._run, heat)
        sides = [each for each in (above, waiting.result()) if each is not None]
        if not sides:
            raise ProgramError("The engine could not make either side.")
        _, side, rebuilt = min(sides, key=lambda each: each[0])
        return replace(twin, side=side), rebuilt

    def _tried(
        self, side: int, whole: PartRun, heat: Future[None] | None
    ) -> tuple[float, int, TriangleMesh] | None:
        try:
            flaws, rebuilt = self._reflected(side, whole, None, heat)
        except ProgramError:
            return None
        return flaws, side, rebuilt

    def _reflected(
        self,
        side: int,
        whole: PartRun,
        rebuilt: TriangleMesh | None,
        heat: Future[None] | None,
    ) -> tuple[float, TriangleMesh]:
        # The quads of that side and their reflection: how many flaws they have, and the surface
        # they were laid out on.
        run = whole.inside(_FOLDERS[side])
        # Only one of the two moves the bar.
        enter = self._enter if whole is self._run else _silent
        enter("Preparing the surface")
        given = map(whole.file, ("surface.npz", "clean.npz", "twin.npz"))
        run.step("even", 0, str(side), *given, run.file("surface.npz"), run.file("clean.npz"))
        rebuilt = rebuilt or run.rebuilt(self._asked.dense, self._asked.side)
        save_mesh(run.path("rebuilt.npz"), rebuilt)
        if heat is not None:
            heat.result()
        enter("Designing the flow")
        self._design(whole, run)
        layout = run.layout()
        enter("Tracing the flow")
        traced = run.traced(layout)
        enter("Placing the quads")
        run.place(traced, self._asked.side)
        enter("Laying the quads on the surface")
        self._fit(run)
        files = (*map(whole.file, ("clean.npz", "twin.npz")), *map(run.file, (PLAIN, "flaws.npy")))
        run.step("count_flaws", 0, str(side), *files)
        return float(numpy.load(run.path("flaws.npy"))), rebuilt

    def _design(self, whole: PartRun, run: PartRun) -> None:
        files = [run.file(name) for name in ("surface.npz", "rebuilt.npz", "flow.npz")]
        if self._asked.sizes:
            turned = run.file("heat.npz")
            run.step("turn_heat", 0, *map(whole.file, ("heat.npz", "twin.npz")), turned)
            files += [turned, *self._asked.sizes]
        with numpy.load(run.path("clean.npz")) as clean:
            # The rest of the quads go where the sides differ.
            final = round(self._asked.final * float(clean["share"]))
        run.step("design", self._asked.side, str(final), *files)

    def _fit(self, side: PartRun, share: float = 1.0) -> None:
        files = ("surface.npz", "clean.npz", "flow.npz", "quads.npz", PLAIN)
        side.step("fit", self._asked.side, *map(side.file, files), str(share))

    def _sewn(self, side: PartRun, name: int, shape: str, quads: str) -> None:
        # From those quads of the side, laid on that shape of it, to the same file of the whole.
        files = [*map(self._run.file, ("clean.npz", "twin.npz"))]
        files += [*map(side.file, (shape, quads)), self._run.file("divided.npz")]
        self._run.step("divide", 0, str(name), *files)
        with numpy.load(self._run.path("divided.npz")) as divided:
            parts = range(int(divided["parts"]))
            room = [float(divided[f"room{part}"]) for part in parts]
            lost = [float(divided[f"lost{part}"]) for part in parts]
            loose = [not len(divided[f"ends{part}"]) for part in parts]
        names = ("surface.npz", "clean.npz", "twin.npz", "divided.npz", quads)
        fillings = []
        for part in parts:
            # Without a piece of its own a whole object of the mesh would be gone.
            best = self._best(part, room[part]) if loose[part] or lost[part] > _ANYWHERE else None
            if best and (loose[part] or best.flaws < lost[part]):
                fillings.append(best.file)
        self._run.step("sew", 0, *map(self._run.file, names), *fillings)

    def _best(self, part: int, room: float) -> Filling | None:
        # The layout with the fewest flaws, or None when the engine finds no way to fill the part.
        found: list[Filling] = []
        tried: set[int] = set()
        for shares in _TRIES:
            # The smallest parts ask for the same number again.
            sizes = {max(_FEWEST, round(share * room)) for share in shares} - tried
            tried |= sizes
            with ThreadPoolExecutor(len(_TRIES[0])) as beside:
                runs = zip((self._run, self._second), sorted(sizes), strict=False)
                made = [beside.submit(self._filled, run, part, quads) for run, quads in runs]
                found += filter(None, (filling.result() for filling in made))
            best = min(found, key=lambda filling: filling.flaws, default=None)
            if best and best.flaws <= _ANYWHERE + _GOOD * room:
                break
        return best

    def _filled(self, whole: PartRun, part: int, quads: int) -> Filling | None:
        run, divided = whole.inside(f"part{part}_{quads}"), whole.file("divided.npz")
        try:
            run.step("open_part", 0, str(part), divided, run.file("part.npz"))
            run.even_out("part.npz", max(_FEWEST_FACES, _FACES * quads))
            run.step("design_part", quads, run.file("part.npz"), run.file("flow.npz"))
            traced = run.traced(run.layout())
            save_mesh(run.path("traced.npz"), traced, corners=numpy.array(run.corners(traced)))
            files = [run.file(name) for name in ("flow.npz", "traced.npz", "border.npy")]
            run.step("place_border", quads, str(part), divided, *files)
            border = numpy.load(run.path("border.npy"))
            # A piece of its own has no opening to fit.
            run.place(traced, quads, border if border.any() else None)
            arguments = (str(part), divided, run.file("flow.npz"), run.file("quads.npz"))
            files = map(whole.file, ("clean.npz", "twin.npz"))
            run.step("fill_part", quads, *files, *arguments, run.file("sewn.npz"))
        except ProgramError:
            return None
        with numpy.load(run.path("sewn.npz")) as sewn:
            return Filling(int(sewn["flaws"]), run.file("sewn.npz"))
