# The canvas runs in stages, one card type at a time: Parts, then Views, 3D and Texture. Play runs
# them all; Next Step runs the stage after the last one that ran, by Play or by hand.
from enum import IntEnum


class Stage(IntEnum):
    PARTS = 0
    VIEWS = 1
    MESH = 2
    TEXTURE = 3

    @property
    def label(self) -> str:
        return _LABELS[self]


_LABELS = {Stage.PARTS: "Parts", Stage.VIEWS: "Views", Stage.MESH: "3D", Stage.TEXTURE: "Texture"}


STAGES = tuple(Stage)


def next_stage(last: Stage | None) -> Stage:
    # After the Texture stage the flow starts over.
    if last is None or last is Stage.TEXTURE:
        return Stage.PARTS
    return Stage(last + 1)


def stages_after(last: Stage | None) -> tuple[Stage, ...]:
    # Every stage once, the next one first: Next Step tries them in this order until one has cards.
    first = next_stage(last)
    return STAGES[first:] + STAGES[:first]


def read_stage(value: object) -> Stage | None:
    # A stage stored on the canvas, or None for a canvas that never ran one.
    try:
        return Stage(int(value))
    except (TypeError, ValueError):
        return None


def flow_progress(
    stages_done: int, stages_total: int, cards_done: int, cards_total: int, running: float
) -> float:
    # Each stage weighs the same; inside one, each card does, the running one by its own progress.
    if stages_total <= 0:
        return 0.0
    stage = (cards_done + running) / cards_total if cards_total else 0.0
    return min(1.0, max(0.0, (stages_done + min(stage, 1.0)) / stages_total))
