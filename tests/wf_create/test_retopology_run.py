import math
import os
import sys
import time
from dataclasses import replace

import numpy
import pytest
from near_twins import on_the_knob, ring_with_a_knob
from quad_doubles import (
    ENGINE_FILES,
    QUAD,
    RESULT,
    TRACED,
    TRIANGLE,
    needs_engine,
    never,
    silent,
    steps,
    torus,
)
from surface_shapes import cube
from test_engine import pid_gone

from wf_create.core import quads as quad_numbers
from wf_create.core.mirror import Plane
from wf_create.core.quads import TriangleMesh
from wf_create.runtime import retopology
from wf_create.runtime.heat import Heat
from wf_create.runtime.programs import GeometryWorker, ProgramCancelled, ProgramError
from wf_create.runtime.quad_engine import QuadEngine
from wf_create.runtime.retopology import (
    Drawing,
    Prepared,
    Quads,
    Retopology,
    retopologize,
)
from wf_create.services.surface_topology import neighbour_mean

# With this many quads the bend of the ring is not a crease of its own.
FINE = 3_000


def task(tmp_path, files=ENGINE_FILES, blender=(sys.executable,), target=1_000) -> Retopology:
    mesh = torus()
    return Retopology(
        numpy.array(mesh.vertices),
        numpy.array(mesh.triangles),
        target,
        blender,
        files,
        tmp_path / "ação" / "run",
    )


@pytest.fixture(autouse=True)
def few_dense_quads(monkeypatch):
    # The ring needs no more, and the steps take seconds instead of a minute.
    monkeypatch.setattr(quad_numbers, "_DENSE", 1_000)
    monkeypatch.setattr(quad_numbers, "_DENSEST", 1_000)


def edges(faces: numpy.ndarray) -> numpy.ndarray:
    pairs = numpy.stack((faces, numpy.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    return numpy.sort(pairs, axis=1)


@needs_engine
def test_retopologize_lays_only_quads_on_the_surface(tmp_path):
    job = task(tmp_path)

    result = retopologize(job, silent, never)

    x, y, z = result.points.T
    assert result.faces.shape[1] == 4
    assert len(result.faces) == pytest.approx(1_000, rel=0.06)
    # The facets of the original torus sit a little inside the round one.
    distance = numpy.abs(numpy.hypot(numpy.hypot(x, y) - 1, z) - 0.4)
    assert distance.max() < 0.002
    assert not job.work.exists()


@needs_engine
def test_retopologize_runs_along_a_drawn_line(tmp_path):
    # A wave around the tube, where the quads alone would go straight.
    turn = numpy.linspace(0, math.tau, 100)
    along, out = 0.3 * numpy.sin(turn), 1 + 0.4 * numpy.cos(turn)
    wave = numpy.stack((out * numpy.cos(along), out * numpy.sin(along), 0.4 * numpy.sin(turn)), 1)
    job = replace(task(tmp_path, target=FINE), drawing=Drawing.of([(wave, True)]))

    guided = retopologize(job, silent, never)
    alone = retopologize(replace(job, drawing=None), silent, never)

    assert _slant(guided, wave) < 0.6 * _slant(alone, wave)


@needs_engine
def test_retopologize_makes_loops_inside_a_circle_drawn_on_a_wall(tmp_path):
    # On top of the ring at one side of the mirror, so that the other side gets one as well.
    turn = numpy.linspace(0, math.tau, 60)
    circle = numpy.stack((0.7 + 0.2 * numpy.cos(turn), 0.7 + 0.2 * numpy.sin(turn), 0 * turn), 1)
    circle[:, 2] = numpy.sqrt(0.4**2 - (numpy.hypot(circle[:, 0], circle[:, 1]) - 1) ** 2)
    job = replace(task(tmp_path), planes=(Plane(0, 0.0),), drawing=Drawing.of([(circle, True)]))

    result = retopologize(job, silent, never)

    x, y, z = result.points.T
    away = numpy.hypot(numpy.abs(x) - 0.7, y - 0.7)
    on_line = (numpy.abs(away - 0.2) < 0.006) & (z > 0)
    pairs = numpy.unique(edges(result.faces), axis=0)
    ring = pairs[on_line[pairs].all(axis=1)]
    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    # Every vertex of the two rings has one edge to each side of it along the line.
    assert len(ring) >= 12
    assert (numpy.bincount(ring.ravel())[on_line[: ring.max() + 1]] == 2).all()
    assert (uses == 2).all()


@needs_engine
def test_retopologize_brings_rows_closer_beside_the_edges_of_a_box(tmp_path):
    box = cube(40)
    job = replace(task(tmp_path, target=FINE), points=box.points, triangles=box.triangles)

    result = retopologize(job, silent, never)

    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    from_edge = 1 - numpy.sort(numpy.abs(result.points), axis=1)[:, 1]
    side = math.sqrt(24 / FINE)
    beside = (from_edge > 0.1 * side) & (from_edge < 0.6 * side)
    assert (uses == 2).all()
    assert len(result.faces) == pytest.approx(FINE, rel=0.06)
    # As many as there are vertices along the edges, at least.
    assert beside.sum() > 24 / side


def _slant(result: Quads, line: numpy.ndarray) -> float:
    # In degrees, between the line and the sides of the quads around it that run most like it.
    starts, ends = result.points[edges(result.faces)].transpose(1, 0, 2)
    way = (ends - starts) / numpy.linalg.norm(ends - starts, axis=1)[:, None]
    steps = numpy.diff(line, axis=0)
    steps /= numpy.linalg.norm(steps, axis=1)[:, None]
    middles = (line[:-1] + line[1:]) / 2
    apart = numpy.linalg.norm(middles[:, None] - (starts + ends) / 2, axis=2)
    alike = numpy.abs((way[apart.argsort(axis=1)[:, :4]] * steps[:, None]).sum(axis=2))
    return float(numpy.degrees(numpy.arccos(numpy.minimum(alike.max(axis=1), 1))).mean())


@needs_engine
def test_retopologize_mirrored_makes_two_sides_that_match(tmp_path):
    job = replace(task(tmp_path), planes=(Plane(0, 0.0), Plane(2, 0.0, -1)))

    result = retopologize(job, silent, never)

    x, y, z = result.points.T
    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    places = {tuple(point) for point in (result.points + 0.0).tolist()}
    assert len(result.faces) == pytest.approx(1_000, rel=0.06)
    assert (uses == 2).all()
    assert {(-x, y, -z) for x, y, z in places} == places
    assert numpy.abs(numpy.hypot(numpy.hypot(x, y) - 1, z) - 0.4).max() < 0.003


@needs_engine
def test_retopologize_makes_both_sides_alike_but_for_the_knob_on_one_of_them(tmp_path, monkeypatch):
    monkeypatch.setattr(quad_numbers, "_DENSE", FINE)
    monkeypatch.setattr(quad_numbers, "_DENSEST", FINE)
    surface = ring_with_a_knob()
    job = replace(task(tmp_path, target=2_000), points=surface.points, triangles=surface.triangles)

    result = retopologize(job, silent, never)

    middles = result.points[result.faces].mean(axis=1)
    twin = result.prepared.twin
    mirrored = middles * (-1, 1, 1) + (2 * twin.place, 0, 0)
    away = numpy.linalg.norm(mirrored[:, None] - middles, axis=2).min(axis=1)
    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    assert (away[~on_the_knob(middles)] < 0.03).mean() > 0.95
    assert (uses == 2).all()
    # The knob stands as far out as before.
    assert result.points[:, 1].min() == pytest.approx(surface.points[:, 1].min(), abs=0.03)
    assert len(result.faces) == pytest.approx(2_000, rel=0.1)


@needs_engine
def test_retopologize_a_twin_that_cannot_be_sewn_gets_the_quads_of_any_other(tmp_path, monkeypatch):
    job = task(tmp_path)
    work_on, tried = GeometryWorker.run, []

    def failing(worker, arguments, cancelled):
        if arguments[0] == "divide":
            tried.append(True)
            raise ProgramError("No way to sew it.")
        work_on(worker, arguments, cancelled)

    monkeypatch.setattr(GeometryWorker, "run", failing)
    result = retopologize(job, silent, never)
    monkeypatch.setattr(retopology, "found_twin", lambda *_: None)
    alone = retopologize(replace(job, work=tmp_path / "alone"), silent, never)

    assert tried
    assert result.prepared.twin is None
    assert numpy.array_equal(result.points, alone.points)
    assert numpy.array_equal(result.faces, alone.faces)


@needs_engine
def test_retopologize_a_twin_uses_the_side_the_engine_can_make(tmp_path, monkeypatch):
    place = QuadEngine.place

    def placed(engine, traced, target, work, *more):
        if "above" in work.parts:
            raise ProgramError("Not this one.")
        return place(engine, traced, target, work, *more)

    monkeypatch.setattr(QuadEngine, "place", placed)

    result = retopologize(task(tmp_path), silent, never)

    assert result.prepared.twin.side == -1
    assert len(result.faces) == pytest.approx(1_000, rel=0.06)


@needs_engine
def test_retopologize_a_drawn_mesh_is_not_made_from_one_side(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(retopology, "found_twin", lambda *_: asked.append(True))
    line = numpy.array([(1.4, 0, 0), (1.38, 0.2, 0), (1.35, 0.35, 0)])

    retopologize(replace(task(tmp_path), drawing=Drawing.of([(line, False)])), silent, never)

    assert not asked


@needs_engine
def test_retopologize_takes_out_the_quads_the_shape_does_not_need(tmp_path, monkeypatch):
    monkeypatch.setattr(quad_numbers, "_DENSE", FINE)
    planes = (Plane(0, 0.0), Plane(1, 0.0))

    result = retopologize(replace(task(tmp_path), planes=planes), silent, never)

    x, y, z = result.points.T
    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    assert len(result.faces) == pytest.approx(1_000, rel=0.06)
    assert (uses == 2).all()
    # No further off than half the sagitta of a ring with fifteen sides.
    assert numpy.abs(numpy.hypot(numpy.hypot(x, y) - 1, z) - 0.4).max() < 0.02


@needs_engine
def test_retopologize_without_a_target_makes_what_the_shape_needs(tmp_path, monkeypatch):
    monkeypatch.setattr(quad_numbers, "_DENSE", FINE)

    result = retopologize(task(tmp_path, target=None), silent, never)

    assert result.faces.shape[1] == 4
    # The tube of the ring bends by 1 / 0.4 everywhere: 150 times that times the root of its area.
    assert len(result.faces) == pytest.approx(1_490, rel=0.06)


@needs_engine
def test_retopologize_closes_a_tear_of_the_mesh(tmp_path):
    job = task(tmp_path)
    torn = replace(job, triangles=numpy.delete(job.triangles, [100, 101], axis=0))

    result = retopologize(torn, silent, never)

    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    assert (uses == 2).all()
    _, uses = numpy.unique(edges(result.prepared.triangles), axis=0, return_counts=True)
    assert (uses == 2).all()


@needs_engine
def test_retopologize_with_detail_makes_small_quads_where_the_map_is_hot(tmp_path, monkeypatch):
    monkeypatch.setattr(quad_numbers, "_DENSE", FINE)
    monkeypatch.setattr(quad_numbers, "_DENSEST", FINE)
    job = task(tmp_path)
    hot = numpy.clip(0.5 + 2 * job.points[:, :1], 0, 1)
    heat = Heat(job.points, job.triangles, numpy.repeat(hot, 5, axis=1))

    # One number of quads more or less moves the sizes of a single run by a fifth.
    contrasts = []
    for target in (950, 1_000, 1_050):
        warm = replace(job, target_quads=target, detail=1.0, heat=heat)
        result = retopologize(warm, silent, never)
        corners = result.points[result.faces]
        sides = numpy.linalg.norm(corners - numpy.roll(corners, 1, axis=1), axis=2).mean(axis=1)
        place = corners.mean(axis=1)[:, 0]
        cold_side, hot_side = sides[place < -0.5], sides[place > 0.5]
        contrasts.append(numpy.median(cold_side) / numpy.median(hot_side))
        assert len(result.faces) == pytest.approx(target, rel=0.06)

    assert numpy.mean(contrasts) > 1.8


@needs_engine
def test_retopologize_with_detail_reads_the_map_it_does_not_have(tmp_path):
    result = retopologize(replace(task(tmp_path), detail=0.5), silent, never)

    assert len(result.faces) == pytest.approx(1_000, rel=0.06)


@needs_engine
def test_retopologize_again_starts_from_the_surface_it_rebuilt(tmp_path, monkeypatch):
    first = retopologize(task(tmp_path), silent, never)
    monkeypatch.delattr(QuadEngine, "rebuild")

    again = retopologize(replace(task(tmp_path), prepared=first.prepared), silent, never)

    assert numpy.array_equal(again.faces, first.faces)
    assert again.points == pytest.approx(first.points)


@needs_engine
def test_retopologize_traces_again_what_the_engine_left_out(tmp_path, monkeypatch):
    # The first tracing loses the top of the ring, which two lines close in.
    turn = numpy.linspace(0, math.tau, 100)
    across = (math.tau / 6, math.tau / 3)
    closed_in = [
        numpy.stack((out * numpy.cos(turn), out * numpy.sin(turn), numpy.full(100, height)), 1)
        for out, height in ((1 + 0.4 * math.cos(b), 0.4 * math.sin(b)) for b in across)
    ]
    layouts, trace = [], QuadEngine.trace

    def losing(engine, layout, *how):
        layouts.append(layout)
        traced = trace(engine, layout, *how)
        if len(layouts) > 1:
            return traced
        heights = numpy.array(traced.vertices)[numpy.array(traced.triangles)][:, :, 2].mean(axis=1)
        kept = numpy.array(traced.triangles)[heights < 0.4 * math.sin(across[0])]
        return TriangleMesh(traced.vertices, tuple(map(tuple, kept.tolist())))

    monkeypatch.setattr(QuadEngine, "trace", losing)

    drawing = Drawing.of([(line, True) for line in closed_in])
    job = replace(task(tmp_path, target=FINE), drawing=drawing)
    result = retopologize(job, silent, never)

    _, uses = numpy.unique(edges(result.faces), axis=0, return_counts=True)
    assert (uses == 2).all()
    assert len(layouts) == 2
    assert set(layouts[1].sharp) < set(layouts[0].sharp)


def test_retopologize_moves_the_bar_forward_through_every_step(scripted_engine, tmp_path):
    files = scripted_engine(steps(trace=TRACED, place=f"{QUAD} > {RESULT}")).files
    reports = []

    retopologize(task(tmp_path, files), lambda *report: reports.append(report), never)

    progress = [report[0] for report in reports]
    assert progress == sorted(progress)
    assert 0 <= progress[0] < progress[-1] <= 1
    assert list(dict.fromkeys(message for _, message in reports)) == [
        "Cleaning the mesh",
        "Preparing the surface",
        "Designing the flow",
        "Tracing the flow",
        "Placing the quads",
        "Laying the quads on the surface",
    ]


@needs_engine
def test_retopologize_smooth_takes_the_bumps_out(tmp_path):
    job = task(tmp_path, target=FINE)
    noise = numpy.random.default_rng(0).normal(0, 0.004, job.points.shape)
    job = replace(job, points=job.points + noise)

    rough = retopologize(job, silent, never)
    smooth = retopologize(replace(job, prepared=rough.prepared, smooth=1.0), silent, never)

    def bumps(quads: Quads) -> float:
        # How far each vertex stands from the ones around it, over the round shape.
        x, y, z = quads.points.T
        height = numpy.hypot(numpy.hypot(x, y) - 1, z)[:, None]
        around = neighbour_mean(height, numpy.unique(edges(quads.faces), axis=0))
        return float((height - around).std())

    assert bumps(smooth) < 0.6 * bumps(rough)


def test_retopologize_result_with_a_triangle_raises(scripted_engine, tmp_path):
    files = scripted_engine(steps(trace=TRACED, place=f"{TRIANGLE} > {RESULT}")).files

    with pytest.raises(ProgramError, match="not quads"):
        retopologize(task(tmp_path, files), silent, never)


@pytest.mark.skipif(os.name == "nt", reason="the stand-in Blender is a shell script")
def test_retopologize_cancelled_stops_blender_and_deletes_the_files(tmp_path):
    blender = tmp_path / "blender"
    pid = tmp_path / "pid"
    blender.write_text(f"#!/bin/sh\necho $$ > {pid}.new; mv {pid}.new {pid}; sleep 30\n")
    blender.chmod(0o700)
    job = task(tmp_path, blender=(str(blender),))

    with pytest.raises(ProgramCancelled):
        retopologize(job, silent, pid.exists)

    assert pid_gone(int(pid.read_text()))
    assert not job.work.exists()


def test_retopologize_cancelled_at_the_last_moment_gives_nothing(scripted_engine, tmp_path):
    files = scripted_engine(steps(trace=TRACED, place=f"{QUAD} > {RESULT}")).files
    job = task(tmp_path, files)

    with pytest.raises(ProgramCancelled):
        retopologize(job, silent, (job.work / "fitted.npz").exists)


def test_retopologize_that_fails_does_not_wait_for_the_map(tmp_path, monkeypatch):
    work_on, stopped = GeometryWorker.run, []

    def reading(worker, arguments, cancelled):
        if arguments[0] != "heat":
            work_on(worker, arguments, cancelled)
            return
        end = time.monotonic() + 20
        while time.monotonic() < end and not stopped:
            time.sleep(0.01)
            stopped.extend([True] * cancelled())
        raise ProgramCancelled("Cancelled.")

    monkeypatch.setattr(GeometryWorker, "run", reading)
    job = replace(task(tmp_path, files=tmp_path / "no_engine"), detail=0.5)

    with pytest.raises(ProgramError, match="not part of this build"):
        retopologize(job, silent, never)

    assert stopped


def test_retopologize_mesh_without_a_surface_says_why(tmp_path):
    job = task(tmp_path)
    empty = Retopology(
        numpy.zeros((3, 3)), numpy.array([(0, 1, 2)]), 1_000, job.blender, ENGINE_FILES, job.work
    )

    with pytest.raises(ProgramError, match="no surface"):
        retopologize(empty, silent, never)

    assert not job.work.exists()


def test_retopologize_releases_nothing_after_the_last_tracing(tmp_path, monkeypatch):
    # Every tracing leaves a hole, whatever is let go.
    steps_done, work_on = [], GeometryWorker.run
    whole = torus()

    def losing(*_):
        steps_done.append("trace")
        return TriangleMesh(whole.vertices, whole.triangles[1:])

    def releasing(worker, arguments, cancelled):
        if arguments[0] != "release":
            work_on(worker, arguments, cancelled)
            return
        steps_done.append("release")
        with numpy.load(job.work / "flow.npz") as flow:
            designed = dict(flow)
        numpy.savez(job.work / "flow.npz", **designed | {"sharp": designed["sharp"][1:]})

    def stopping(*_):
        raise ProgramError("Far enough")

    monkeypatch.setattr(QuadEngine, "trace", losing)
    monkeypatch.setattr(QuadEngine, "place", stopping)
    monkeypatch.setattr(GeometryWorker, "run", releasing)
    ring = numpy.array(
        [(1.4 * math.cos(a), 1.4 * math.sin(a), 0) for a in numpy.linspace(0, math.tau, 100)]
    )
    job = replace(task(tmp_path, target=FINE), drawing=Drawing.of([(ring, True)]))
    job = replace(job, prepared=Prepared(job.points, job.triangles, job.points, whole))

    with pytest.raises(ProgramError, match="Far enough"):
        retopologize(job, silent, never)

    assert steps_done == ["trace", "release", "trace", "release", "trace"]
