import threading
from concurrent.futures import Future

import numpy
import pytest

from wf_create.runtime.corner_run import FOLLOWED, PLAIN
from wf_create.runtime.programs import ProgramError
from wf_create.runtime.retopology_part import PartRun
from wf_create.runtime.twin_run import Asked, Twin, TwinRun


class Recorder:
    # Takes the steps down, and finds one part of so many quads that differs.
    def __init__(self, work, room: float) -> None:
        self.steps, self.work, self.room = [], work, room
        self._lock = threading.Lock()

    def run(self, arguments, _cancelled) -> None:
        with self._lock:
            self.steps.append(arguments)
        step, *_, output = arguments
        if step == "count_flaws":
            numpy.save(self.work / output, numpy.array(5.0 if "above" in output else 2.0))
        elif step == "divide":
            found = {"room0": self.room, "lost0": 100.0, "ends0": numpy.array([8])}
            numpy.savez(self.work / output, parts=1, **found)
        elif step == "even":
            numpy.savez(self.work / output, share=1.0)
        elif step == "open_part":
            raise ProgramError("Nothing fits.")


class Corners:
    # Lays the plain quads once, and the ones that follow the corners after them.
    def follow(self, side, _quads, _name) -> Future:
        numpy.savez(side.path(FOLLOWED))
        done = Future()
        done.set_result(None)
        return done

    def held(self, lay, follow) -> str:
        lay(1.0)
        follow()
        return FOLLOWED


def made(tmp_path, monkeypatch, room: float) -> tuple[Twin, Recorder]:
    monkeypatch.setattr(PartRun, "rebuilt", lambda *_: _Nothing())
    for name in ("layout", "traced", "place"):
        monkeypatch.setattr(PartRun, name, lambda *_: None)
    recorder = Recorder(tmp_path, room)
    run = PartRun(recorder, None, tmp_path, lambda: False)
    asked = Asked(dense=100, side=50, final=0, sizes=())

    sides = TwinRun(run, recorder, asked, lambda _: None)
    twin, _ = sides.made(Twin(0.0, 0.0, numpy.zeros(1, dtype=bool)), None, None)
    sides.held(twin.side, Corners())
    return twin, recorder


class _Nothing:
    vertices = triangles = ()


def test_made_keeps_the_side_with_the_fewest_flaws(tmp_path, monkeypatch):
    twin, recorder = made(tmp_path, monkeypatch, room=100)

    assert twin.side == -1
    assert [step[2] for step in recorder.steps if step[0] == "divide"] == ["-1", "-1"]


@pytest.mark.parametrize(("room", "tries"), [(100, 6), (5, 1)])
def test_made_lays_a_part_out_once_for_each_number_of_quads(tmp_path, monkeypatch, room, tries):
    _, recorder = made(tmp_path, monkeypatch, room)

    outputs = [step[-1] for step in recorder.steps if step[0] == "open_part"]
    # The plain quads and the ones that follow the corners.
    assert len(outputs) == 2 * tries
    assert len(set(outputs)) == tries


def test_made_leaves_the_reflected_quads_where_nothing_fits(tmp_path, monkeypatch):
    _, recorder = made(tmp_path, monkeypatch, room=100)

    sewn = [step[-1] for step in recorder.steps if step[0] == "sew"]
    assert sewn == [PLAIN, FOLLOWED]
