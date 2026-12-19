# Play, Next Step and Pause on the canvas header. Play runs the whole flow, stage by stage; Next
# Step runs the stage after the last one that ran. Both run only the cards that have not made
# their result yet, as the user set them. Each card runs through its own Generate button, one at a
# time, lit while it runs; a timer starts the next one once the last has finished.
from dataclasses import dataclass, field
from enum import Enum, auto

import bpy

from .. import redraw, state
from ..canvas.cards import (
    GENERATE_ID,
    GENERATE_PARTS_ID,
    GENERATE_TEXTURE_ID,
    GENERATE_VIEWS_ID,
    SUGGEST_PARTS_ID,
    TREE_ID,
    WF_CreateNodeMesh,
    WF_CreateNodeParts,
    WF_CreateNodeTexture,
    WF_CreateNodeViews,
    card_mesh,
    image_source,
    texture_blocked,
    view_source,
    wired_image,
)
from ..canvas.tree import find_canvas, last_stage, mark_stage
from ..core.flow import STAGES, Stage, flow_progress, stages_after
from ..services.part_cards import keep_whole, needs_parts, part_card, take_apart
from ..services.texture import painted

PLAY_ID = "wf_create.play"
NEXT_STEP_ID = "wf_create.next_step"
PAUSE_ID = "wf_create.pause"
STOP_ID = "wf_create.stop_flow"
_TICK_SECONDS = 0.5
# The tint of the running card, so it stands out on the canvas.
_LIT_COLOR = (0.85, 0.5, 0.1)
_STAGE_CARDS = {
    Stage.PARTS: WF_CreateNodeParts,
    Stage.VIEWS: WF_CreateNodeViews,
    Stage.MESH: WF_CreateNodeMesh,
    Stage.TEXTURE: WF_CreateNodeTexture,
}


class Action(Enum):
    SUGGEST = auto()
    GENERATE = auto()
    SHAPE = auto()
    REFINE = auto()


@dataclass
class _Step:
    node: str
    action: Action = Action.GENERATE
    token: str = ""
    # One row of a Parts card, or -1 for every chosen row.
    row: int = -1


@dataclass
class Plan:
    tree: str
    stages: list[Stage]
    # Play starts from the image: an image without a Parts card gets one.
    from_image: bool = False
    steps: list[_Step] = field(default_factory=list)
    stages_total: int = 0
    # The steps the current stage started with, for the progress bar.
    stage_steps: int = 0
    started: bool = False
    paused: bool = False
    last_action: Action | None = None
    # The engine memory is freed once the cancelled card has stopped.
    free_memory: bool = False
    # The lit card and the colour it had before, given back once it stops.
    lit: tuple[str, bool, tuple[float, float, float]] | None = None


# Like state.job, the one plan lives across operator calls; it holds names, never datablocks.
_plan: Plan | None = None


def current_plan() -> Plan | None:
    return _plan


def ordered_cards(tree: bpy.types.NodeTree, stage: Stage) -> list[bpy.types.Node]:
    # Top to bottom, then left to right, as the cards sit on the canvas.
    kind = _STAGE_CARDS[stage]
    cards = [node for node in tree.nodes if isinstance(node, kind)]
    return sorted(cards, key=lambda node: (-node.location.y, node.location.x))


def can_run(card: bpy.types.Node, stage: Stage) -> bool:
    try:
        if stage is Stage.PARTS:
            image_source(wired_image(card))
        elif stage is Stage.VIEWS:
            source = view_source(card)
            if source is None or not card.wanted():
                return False
            image_source(source)
        elif stage is Stage.MESH:
            image_source(wired_image(card))
        else:
            return texture_blocked(card, card_mesh(card)) is None
    except ValueError:
        return False
    return True


def missing_rows(card: bpy.types.Node) -> list[int]:
    # The chosen rows of a Parts card that have no Part card yet.
    tree = card.id_data
    return [row for row in card.chosen_rows() if part_card(tree, card.items[row].card) is None]


def pending(card: bpy.types.Node, stage: Stage) -> bool:
    # Whether the card still has to make its result; one that made it is left as it is.
    if stage is Stage.PARTS:
        return not card.chosen_rows() or bool(missing_rows(card))
    if stage is Stage.VIEWS:
        return len(card.ready_views()) < len(card.wanted())
    if stage is Stage.MESH:
        obj = card.last_mesh
        return obj is None or not obj.users_scene
    obj = card_mesh(card)
    return obj is None or not painted(obj)


def stage_steps(tree: bpy.types.NodeTree, stage: Stage) -> list[_Step]:
    # Steps that share a model run back to back, each in its own job so a pause loses only one:
    # every suggestion before the drawings, every 3D shape before the refines.
    cards = [
        card for card in ordered_cards(tree, stage) if can_run(card, stage) and pending(card, stage)
    ]
    if stage is Stage.PARTS:
        return _parts_steps(cards)
    if stage is Stage.MESH:
        shape = [card.name for card in cards if not (card.refine and card.shaped.glb)]
        refine = [card.name for card in cards if card.refine]
        return [_Step(name, Action.SHAPE) for name in shape] + [
            _Step(name, Action.REFINE) for name in refine
        ]
    return [_Step(card.name) for card in cards]


def _parts_steps(cards: list[bpy.types.Node]) -> list[_Step]:
    # A card with some parts drawn draws only the rest, one row at a time.
    suggest = [_Step(card.name, Action.SUGGEST) for card in cards if not card.chosen_rows()]
    draw: list[_Step] = []
    for card in cards:
        missing = missing_rows(card)
        if missing and len(missing) < len(card.chosen_rows()):
            draw += [_Step(card.name, row=row) for row in missing]
        else:
            draw.append(_Step(card.name))
    return suggest + draw


def start(tree: bpy.types.NodeTree, stages: list[Stage], *, from_image: bool = False) -> None:
    global _plan  # noqa: PLW0603 - one plan runs at a time, like the engine job
    _plan = Plan(tree.name, stages, from_image, stages_total=len(stages))
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=0.0, persistent=True)


def stop() -> None:
    global _plan  # noqa: PLW0603 - one plan runs at a time, like the engine job
    if _plan is not None:
        _unlight(_plan)
    _plan = None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    # The header still shows the plan running until something redraws it.
    redraw.redraw_all()


def pause() -> None:
    if _plan is None or _plan.paused:
        return
    _plan.paused = True
    if _plan.steps and _plan.steps[0].token and state.generation_running(_plan.steps[0].token):
        state.job.cancel()
        _plan.free_memory = True
    elif not state.job_running():
        state.free_engine_memory()
    # The interrupted card starts over when Play comes back.
    if _plan.steps:
        _plan.steps[0].token = ""
    _unlight(_plan)


def finish() -> None:
    # Forgets the run: the running card stops, and Play later starts from the cards' own state.
    if _plan is None:
        return
    if _plan.steps and _plan.steps[0].token and state.generation_running(_plan.steps[0].token):
        state.job.cancel()
    elif not state.job_running():
        state.free_engine_memory()
    stop()


def resume() -> None:
    if _plan is not None:
        _plan.paused = False


def tick() -> float | None:
    plan = _plan
    if plan is None:
        return None
    # The bar under the buttons follows the running card.
    redraw.redraw_all()
    if state.job_running():
        return _TICK_SECONDS
    tree = bpy.data.node_groups.get(plan.tree)
    if tree is None or not _advance(tree, plan):
        stop()
        return None
    return _TICK_SECONDS


def _advance(tree: bpy.types.NodeTree, plan: Plan) -> bool:
    # Moves the plan on by one card; False once every stage has run.
    if plan.paused:
        if plan.free_memory:
            plan.free_memory = False
            state.free_engine_memory()
        return True
    if plan.steps and plan.steps[0].token:
        if not _finished(tree, plan.steps[0]):
            return True
        _unlight(plan)
        _after(tree, plan, plan.steps.pop(0))
    while plan.steps or _next_stage(tree, plan):
        # A stage whose cards all made their result has no steps; the next stage follows.
        if plan.steps and _launch(tree, plan, plan.steps[0]):
            return True
        if plan.steps:
            plan.steps.pop(0)
    return False


def _next_stage(tree: bpy.types.NodeTree, plan: Plan) -> bool:
    if plan.started:
        mark_stage(tree, plan.stages.pop(0))
        plan.started = False
    if not plan.stages:
        return False
    if plan.stages[0] is Stage.PARTS and plan.from_image:
        take_apart(tree)
    plan.steps = stage_steps(tree, plan.stages[0])
    plan.stage_steps = len(plan.steps)
    plan.started = True
    return True


def _finished(tree: bpy.types.NodeTree, step: _Step) -> bool:
    # The card's own follow-up clears its run token when it has taken the engine's result.
    card = tree.nodes.get(step.node)
    return card is None or card.run_token != step.token


def _after(tree: bpy.types.NodeTree, plan: Plan, step: _Step) -> None:
    card = tree.nodes.get(step.node)
    if card is None or step.action is not Action.SUGGEST:
        return
    if card.chosen_rows():
        return
    plan.steps = [other for other in plan.steps if other.node != card.name]
    keep_whole(tree, card)


def _launch(tree: bpy.types.NodeTree, plan: Plan, step: _Step) -> bool:
    # Pressing the card's own button keeps one path for each card: its checks, its job and the
    # follow-up that takes the result, whether the user or Play starts it.
    card = tree.nodes.get(step.node)
    if card is None:
        return False
    if step.action is Action.REFINE and not card.shaped.glb:
        return False
    idname, values = _button(card, step)
    if step.action is Action.REFINE:
        # The shape model leaves memory once, before the first refine; refines follow warm.
        values = {**values, "free_first": plan.last_action is not Action.REFINE}
    operator = _operator(idname)
    names = {"tree_name": tree.name, "node_name": card.name}
    try:
        operator(**names, **values)
    except RuntimeError as error:
        card.error = str(error).removeprefix("Error: ").strip()
        return False
    step.token = card.run_token
    plan.last_action = step.action
    if step.token:
        _light(plan, card)
    return bool(step.token)


def _light(plan: Plan, card: bpy.types.Node) -> None:
    plan.lit = (card.name, card.use_custom_color, tuple(card.color))
    card.use_custom_color = True
    card.color = _LIT_COLOR


def _unlight(plan: Plan) -> None:
    if plan.lit is None:
        return
    name, used, color = plan.lit
    plan.lit = None
    tree = bpy.data.node_groups.get(plan.tree)
    card = tree.nodes.get(name) if tree is not None else None
    if card is not None:
        card.use_custom_color = used
        card.color = color


def _button(card: bpy.types.Node, step: _Step) -> tuple[str, dict]:
    action = step.action
    if action is Action.SUGGEST:
        return SUGGEST_PARTS_ID, {}
    if isinstance(card, WF_CreateNodeParts):
        return GENERATE_PARTS_ID, {} if step.row < 0 else {"index": step.row}
    if isinstance(card, WF_CreateNodeViews):
        return GENERATE_VIEWS_ID, {}
    if isinstance(card, WF_CreateNodeMesh):
        return GENERATE_ID, {"step": "REFINE" if action is Action.REFINE else "SHAPE"}
    return GENERATE_TEXTURE_ID, {}


def _operator(idname: str) -> object:
    group, name = idname.split(".")
    return getattr(getattr(bpy.ops, group), name)


def _canvas(context: bpy.types.Context) -> bpy.types.NodeTree | None:
    space = context.space_data
    tree = getattr(space, "edit_tree", None)
    if tree is not None and tree.bl_idname == TREE_ID:
        return tree
    return find_canvas(context.blend_data)


def _refusal(tree: bpy.types.NodeTree | None) -> str | None:
    if tree is None:
        return "Open the Create 3D canvas first."
    if state.session is None or state.job is None:
        return "Start the engine in the side panel first."
    if _plan is not None or state.job_running():
        return "The canvas is already running."
    return None


def _anything_to_run(tree: bpy.types.NodeTree) -> bool:
    images = [node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage"]
    return any(needs_parts(image) for image in images) or any(
        stage_steps(tree, stage) for stage in STAGES
    )


class WF_CREATE_OT_play(bpy.types.Operator):
    bl_idname = PLAY_ID
    bl_label = "Play"
    bl_description = (
        "Run every card that has not made its result yet, in flow order: parts, views, 3D, "
        "texture; after a pause, carry on where it stopped"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _plan is not None and _plan.paused:
            resume()
            return {"FINISHED"}
        tree = _canvas(context)
        refusal = _refusal(tree)
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        if not _anything_to_run(tree):
            self.report({"INFO"}, "Every card has already made its result.")
            return {"CANCELLED"}
        start(tree, list(STAGES), from_image=True)
        return {"FINISHED"}


class WF_CREATE_OT_next_step(bpy.types.Operator):
    bl_idname = NEXT_STEP_ID
    bl_label = "Next Step"
    bl_description = (
        "Run the cards of the next type in the flow that have not made their result yet; "
        "after a pause, carry on where it stopped"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _plan is not None and _plan.paused:
            resume()
            return {"FINISHED"}
        tree = _canvas(context)
        refusal = _refusal(tree)
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        stage = next(
            (stage for stage in stages_after(last_stage(tree)) if stage_steps(tree, stage)), None
        )
        if stage is None:
            self.report({"ERROR"}, "No card can run yet.")
            return {"CANCELLED"}
        start(tree, [stage])
        return {"FINISHED"}


class WF_CREATE_OT_pause(bpy.types.Operator):
    bl_idname = PAUSE_ID
    bl_label = "Pause"
    bl_description = "Stop the running card and free the graphics card; Play carries on from it"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _plan is not None and not _plan.paused

    def execute(self, context: bpy.types.Context) -> set[str]:
        pause()
        return {"FINISHED"}


class WF_CREATE_OT_stop_flow(bpy.types.Operator):
    bl_idname = STOP_ID
    bl_label = "Stop"
    bl_description = (
        "Stop the run and forget it; Play then runs again every card that has not made its result"
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _plan is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        finish()
        return {"FINISHED"}


def progress() -> tuple[float, str] | None:
    # The bar on the header: the whole run so far, and the stage with the card it is on.
    plan = _plan
    if plan is None:
        return None
    running = plan.steps[0].token if plan.steps else ""
    fraction = state.job.snapshot().progress if state.generation_running(running) else 0.0
    done = plan.stage_steps - len(plan.steps)
    factor = flow_progress(
        plan.stages_total - len(plan.stages), plan.stages_total, done, plan.stage_steps, fraction
    )
    if plan.paused:
        return factor, "Paused"
    if not plan.stages or not plan.stage_steps:
        return factor, ""
    card = min(done + 1, plan.stage_steps)
    return factor, f"{plan.stages[0].label} {card}/{plan.stage_steps}"


def draw_header(header: bpy.types.Header, context: bpy.types.Context) -> None:
    space = context.space_data
    if getattr(space, "tree_type", None) != TREE_ID:
        return
    layout = header.layout
    layout.separator_spacer()
    row = layout.row(align=True)
    paused = _plan is not None and _plan.paused
    running = _plan is not None and not paused
    play = row.row(align=True)
    play.enabled = not running
    play.operator(PLAY_ID, text="", icon="PLAY")
    play.operator(NEXT_STEP_ID, text="", icon="FRAME_NEXT")
    row.operator(PAUSE_ID, text="", icon="PAUSE", depress=paused)
    row.operator(STOP_ID, text="", icon="SNAP_FACE")
    layout.separator_spacer()


classes = (WF_CREATE_OT_play, WF_CREATE_OT_next_step, WF_CREATE_OT_pause, WF_CREATE_OT_stop_flow)


def register() -> None:
    bpy.types.NODE_HT_header.append(draw_header)


def unregister() -> None:
    bpy.types.NODE_HT_header.remove(draw_header)
    stop()
