import numpy
import pytest

from wf_create.runtime.beside import Beside
from wf_create.runtime.corner_run import FIRM, FOLLOWED, PLAIN, CornerRun
from wf_create.runtime.programs import ProgramCancelled, ProgramError
from wf_create.runtime.retopology_part import PartRun


class Recorder:
    # Takes the steps down. The thinner rows add a fifth to the quads.
    def __init__(self, work, better: bool) -> None:
        self.steps, self._work, self._better = [], work, better

    def run(self, arguments, _cancelled) -> None:
        self.steps.append(arguments[0])
        *_, plain, output = arguments
        if arguments[0] == "reinforce":
            save_quads(self._work / output, round(1.2 * count(self._work / plain)))
        elif arguments[0] == "choose":
            numpy.save(self._work / output, self._better)


def save_quads(path, quads: int) -> None:
    numpy.savez(path, quads=numpy.zeros((quads, 4)))


def count(path) -> int:
    with numpy.load(path) as mesh:
        return len(mesh["quads"])


def held(tmp_path, *, asked=None, better=True, follow=None) -> tuple[str, Recorder]:
    recorder = Recorder(tmp_path, better)
    run = PartRun(recorder, None, tmp_path, lambda: False)

    def followed() -> None:
        save_quads(tmp_path / FOLLOWED, 1_000)

    with Beside(run, recorder) as beside:
        corners = CornerRun(run, beside, asked)
        corners.read()
        best = corners.held(
            lambda share: save_quads(tmp_path / PLAIN, round(share * 1_000)), follow or followed
        )
    return best, recorder


@pytest.mark.parametrize(("better", "best"), [(True, FOLLOWED), (False, FIRM)])
def test_held_gives_the_quads_that_stay_on_the_corners(tmp_path, better, best):
    assert held(tmp_path, better=better)[0] == best


def test_held_without_quads_that_follow_the_corners_gives_the_plain_ones(tmp_path):
    best, recorder = held(tmp_path, follow=lambda: None)

    assert best == FIRM
    assert "choose" not in recorder.steps


def test_held_goes_on_when_the_quads_that_follow_the_corners_fail(tmp_path):
    def failing() -> None:
        raise ProgramError("No way.")

    assert held(tmp_path, follow=failing)[0] == FIRM


def test_held_makes_room_for_the_thinner_rows_in_the_number_asked_for(tmp_path):
    held(tmp_path, asked=1_000, better=False)

    assert count(tmp_path / FIRM) == pytest.approx(1_000, rel=0.01)


def test_held_adds_the_thinner_rows_to_what_the_shape_needs(tmp_path):
    held(tmp_path, better=False)

    assert count(tmp_path / FIRM) == 1_200


def test_beside_stops_its_step_when_the_rest_fails(tmp_path):
    class Waiting:
        def run(self, _arguments, cancelled) -> None:
            while not cancelled():
                pass
            raise ProgramCancelled("Cancelled.")

    run = PartRun(None, None, tmp_path, lambda: False)

    with pytest.raises(ProgramError), Beside(run, Waiting()) as beside:
        waiting = beside.later("corners", 0)
        raise ProgramError("Something else broke.")

    assert isinstance(waiting.exception(), ProgramCancelled)
