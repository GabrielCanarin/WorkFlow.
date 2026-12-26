# One retopology from start to finish on the worker thread: a background Blender cleans the mesh,
# the engine rebuilds it, Blender designs the flow the quads follow, the engine fills it with quads
# and Blender takes out the ones the shape does not need and holds its strong corners.
import contextlib
import math
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, TriangleMesh, dense_quads
from .beside import Beside
from .corner_run import PLAIN, CornerRun
from .files import Cancelled
from .heat import Heat, Strokes, save_heat
from .jobs import Report
from .programs import GeometryWorker, ProgramCancelled, ProgramError
from .quad_engine import QuadEngine
from .retopology_part import PartRun, save_mesh
from .twin_run import Asked, Twin, TwinRun, found_twin, save_twin

# The part of the bar each step takes.
_STEPS = {
    "Cleaning the mesh": (0.0, 0.25),
    "Preparing the surface": (0.25, 0.4),
    "Designing the flow": (0.4, 0.65),
    "Tracing the flow": (0.65, 0.85),
    "Placing the quads": (0.85, 0.95),
    "Laying the quads on the surface": (0.95, 1.0),
}
# How fast the bar moves inside a step whose program does not say how far it is.
_STEP_SECONDS = 25.0


@dataclass(frozen=True)
class Prepared:
    # The mesh without its tears and its small relief, where its points were with the relief, and
    # what the engine made of it before it knew the sizes. The next run of the same mesh can start
    # from here.
    points: numpy.ndarray
    triangles: numpy.ndarray
    detailed: numpy.ndarray
    # The whole mesh, the part beside its mirrors or the side of the twin that was made.
    rebuilt: TriangleMesh
    # Of a mesh without mirrors whose sides are nearly alike.
    twin: Twin | None = None


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray
    prepared: Prepared
    # What was painted on the original, on each point of the quads.
    paint: numpy.ndarray | None = None


@dataclass(frozen=True)
class Drawing:
    # The lines the user drew, one after the other: where each one ends and whether it closes.
    points: numpy.ndarray
    ends: numpy.ndarray
    closed: numpy.ndarray

    @classmethod
    def of(cls, lines: Sequence[tuple[numpy.ndarray, bool]]) -> Self | None:
        if not lines:
            return None
        return cls(
            numpy.concatenate([points for points, _ in lines]),
            numpy.cumsum([len(points) for points, _ in lines]),
            numpy.array([closed for _, closed in lines]),
        )


@dataclass(frozen=True)
class Retopology:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # None for as many as the shape needs.
    target_quads: int | None
    # A Blender that runs the script and the arguments that come after.
    blender: tuple[str, ...]
    engine_files: Path
    # A folder of this run alone, deleted at the end.
    work: Path
    planes: tuple[Plane, ...] = ()
    # From 0 to 1: how much the quads change size, and how high a detail stands to count.
    detail: float = 0.0
    relief: float = 0.0
    # Read from the mesh when the quads change size and it is not there yet.
    heat: Heat | None = None
    # From an earlier run of the same mesh and planes, with as many dense quads.
    prepared: Prepared | None = None
    strokes: Strokes | None = None
    drawing: Drawing | None = None
    # From 0 to 1: how many of the bumps to take out of the quads.
    smooth: float = 0.0


class _Progress:
    # The programs run for a long time in silence, so the bar creeps towards the next step.
    def __init__(self, report: Report, cancelled: Cancelled) -> None:
        self._report = report
        self._cancelled = cancelled
        self._message = ""
        self._start = self._end = 0.0
        self._since = 0.0
        self._reached = 0.0

    def enter(self, message: str) -> None:
        self._message = message
        self._start, self._end = _STEPS[message]
        self._since = time.monotonic()
        self._show(self._start)

    def cancelled(self) -> bool:
        share = 1 - math.exp((self._since - time.monotonic()) / _STEP_SECONDS)
        self._show(self._start + share * (self._end - self._start))
        return self._cancelled()

    def stopped(self) -> bool:
        # For what runs beside the step shown on the bar.
        return self._cancelled()

    def _show(self, place: float) -> None:
        # A step that is done again does not take the bar back.
        self._reached = max(self._reached, place)
        self._report(self._reached, self._message)


def retopologize(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    progress = _Progress(report, cancelled)
    task.work.mkdir(parents=True)
    # Opened first, the Blenders are ready by the time the mesh is.
    beside = GeometryWorker(task.blender, task.work, "beside")
    try:
        with GeometryWorker(task.blender, task.work) as worker, beside as second:
            engine = QuadEngine(task.engine_files)
            run = PartRun(worker, engine, task.work, progress.cancelled)
            # Asked beside the step shown on the bar.
            with Beside(replace(run, cancelled=progress.stopped), second) as others:
                return _Run(task, progress, run, others).quads()
    finally:
        shutil.rmtree(task.work, ignore_errors=True)


class _Run:
    def __init__(self, task: Retopology, progress: _Progress, run: PartRun, beside: Beside) -> None:
        self._task = task
        self._progress = progress
        self._whole = run
        self._beside = beside
        self._corners = CornerRun(run, beside, task.target_quads)
        # Of the whole mesh, and of the part beside the mirrors.
        self._dense = dense_quads(task.target_quads)
        self._part = part_quads(self._dense, task.planes)
        # None when the map of the detail is known or not wanted.
        self._heat: Future[None] | None = None

    def quads(self) -> Quads:
        self._progress.enter("Cleaning the mesh")
        self._write_task()
        self._write_clean()
        if self._task.detail and self._task.heat is None:
            self._heat = self._beside.later("heat", 0, "clean.npz", "heat.npz")
        self._corners.read()
        twin = self._twin()
        if twin is not None:
            with contextlib.suppress(ProgramError):
                return self._finished(*self._twin_quads(twin))
        return self._finished(*self._plain_quads())

    def _plain_quads(self) -> tuple[Prepared, str]:
        prepared = self._prepared()
        layout = self._designed()
        self._progress.enter("Tracing the flow")
        traced = self._whole.traced(layout)
        self._progress.enter("Placing the quads")
        self._whole.place(traced, self._part)
        self._progress.enter("Laying the quads on the surface")
        following = self._corners.follow(self._whole, self._part)
        files = ("surface.npz", "clean.npz", "flow.npz", "quads.npz", PLAIN)

        def lay(share: float) -> None:
            self._whole.step("fit", self._part, *files, str(share))

        return prepared, self._corners.held(lay, following.result)

    def _twin(self) -> Twin | None:
        # Asked only of a mesh without a mirror and with nothing drawn on it: what is drawn on one
        # side is meant for that side.
        task = self._task
        if task.planes or task.strokes is not None or task.drawing is not None:
            return None
        if task.prepared is None:
            heat = ("heat.npz",) if task.heat is not None else ()
            return found_twin(self._whole, self._dense, task.target_quads or 0, *heat)
        if twin := task.prepared.twin:
            save_twin(self._whole, twin)
        return twin

    def _twin_quads(self, twin: Twin) -> tuple[Prepared, str]:
        task = self._task
        half = (Plane(0, twin.place),)
        asked = Asked(
            self._dense,
            part_quads(self._dense, half),
            part_quads(task.target_quads, half) if task.target_quads else 0,
            (str(task.detail), str(task.relief)) if task.detail else (),
        )
        known = task.prepared.rebuilt if task.prepared else None
        with GeometryWorker(task.blender, task.work, "other") as other:
            run = TwinRun(self._whole, other, asked, self._progress.enter)
            twin, rebuilt = run.made(twin, known, self._heat)
            best = run.held(twin.side, self._corners)
        return self._kept(rebuilt, twin), best

    def _write_task(self) -> None:
        task = self._task
        given = {"points": task.points, "triangles": task.triangles, "planes": _planes(task)}
        given["smooth"] = numpy.array(task.smooth)
        if task.strokes is not None:
            given |= {"facing": task.strokes.facing, "paint": task.strokes.paint}
        if task.drawing is not None:
            given |= {
                "line_points": task.drawing.points,
                "line_ends": task.drawing.ends,
                "line_closed": task.drawing.closed,
            }
        numpy.savez(task.work / "surface.npz", **given)
        if task.heat is not None:
            save_heat(task.work / "heat.npz", task.heat)

    def _write_clean(self) -> None:
        task = self._task
        if task.prepared is None:
            self._whole.step("clean", self._dense, "surface.npz", "clean.npz")
            return
        names = ("points", "triangles", "detailed")
        clean = {name: getattr(task.prepared, name) for name in names}
        numpy.savez(task.work / "clean.npz", planes=_planes(task), **clean)

    def _prepared(self) -> Prepared:
        self._progress.enter("Preparing the surface")
        prepared = self._task.prepared
        if prepared is None or prepared.twin is not None:
            prepared = self._kept(self._whole.rebuilt(self._dense, self._part))
        save_mesh(self._task.work / "rebuilt.npz", prepared.rebuilt)
        if self._heat is not None:
            self._heat.result()
        return prepared

    def _kept(self, rebuilt: TriangleMesh, twin: Twin | None = None) -> Prepared:
        with numpy.load(self._task.work / "clean.npz") as clean:
            names = ("points", "triangles", "detailed")
            return Prepared(*(clean[name] for name in names), rebuilt, twin)

    def _designed(self) -> Layout:
        task = self._task
        self._progress.enter("Designing the flow")
        files = ["surface.npz", "rebuilt.npz", "flow.npz"]
        if task.detail:
            files += ["heat.npz", str(task.detail), str(task.relief)]
        # The worker takes 0 for as many as the shape needs.
        final = part_quads(task.target_quads, task.planes) if task.target_quads else 0
        self._whole.step("design", self._part, str(final), *files)
        return self._whole.layout()

    def _finished(self, prepared: Prepared, best: str) -> Quads:
        # A cancel that arrives with the last file still means nothing is added.
        if self._progress.cancelled():
            raise ProgramCancelled("Cancelled.")
        with numpy.load(self._task.work / best) as made:
            return Quads(made["points"], made["quads"], prepared, made.get("paint"))


def _planes(task: Retopology) -> numpy.ndarray:
    planes = [(plane.axis, plane.place, plane.side) for plane in task.planes]
    return numpy.array(planes).reshape(-1, 3)
