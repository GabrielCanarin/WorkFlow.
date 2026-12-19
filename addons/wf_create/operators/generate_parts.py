# Generate on the Parts card (every ticked row, or one row) and Redo on a Part card (one variation
# or all of them): the worker draws each part alone; when the job ends the Part cards
# receive the images here, on the main thread.
import functools
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import IntProperty, StringProperty

from .. import completion, state
from ..canvas.cards import (
    GENERATE_PARTS_ID,
    REDO_PART_ID,
    WF_CreateNodePart,
    WF_CreateNodeParts,
    image_source,
    part_blocked,
    parts_row,
    wired_image,
)
from ..canvas.tree import find_card, mark_stage
from ..core.flow import Stage
from ..core.graphs import SEED_LIMIT
from ..core.parts_graph import MAX_VARIATIONS, PartsRequest
from ..core.profiles import Profile
from ..runtime.jobs import JobState, Outcome
from ..services.part_cards import add_image, replace_image, set_images, show_part


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    rows: tuple[int, ...]
    names: tuple[str, ...]
    redo: int | None
    run: state.Run[list[list[Path]]]


def _start(
    context: bpy.types.Context,
    parts: WF_CreateNodeParts,
    rows: list[int],
    variations: int,
) -> tuple[str, state.Run[list[list[Path]]], str | None]:
    path = image_source(wired_image(parts))
    token = uuid.uuid4().hex
    request = PartsRequest(
        parts=tuple(parts.items[row].name.strip() for row in rows),
        variations=variations,
        seed=random.randrange(SEED_LIMIT),
        prefix=state.run_folder(token),
        known=tuple(item.name.strip() for item in parts.items if item.name.strip()),
        subject=parts.described(),
    )
    profile = Profile(context.window_manager.wf_create.profile)
    run, note = state.start_parts(request, path, profile, token)
    return token, run, note


def _ended(card: bpy.types.Node | None, pending: _Pending, finished: JobState) -> bool:
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return False
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return False
    if finished.outcome is not Outcome.DONE or pending.run.result is None:
        card.error = finished.error or "The parts failed without saying why."
        return False
    card.error = ""
    return True


def finish_parts(pending: _Pending, finished: JobState) -> None:
    card = find_card(bpy.context.blend_data, pending.tree, pending.node, WF_CreateNodeParts)
    if not _ended(card, pending, finished):
        return
    tree = card.id_data
    for row, name, images in zip(pending.rows, pending.names, pending.run.result, strict=True):
        found = _row_named(card, row, name)
        if found is not None:
            show_part(tree, card, found, images)
    _undo_step("Generate Parts")


def _row_named(card: WF_CreateNodeParts, row: int, name: str) -> int | None:
    # Rows may move while the job runs; the part's name finds its row again.
    if row < len(card.items) and card.items[row].name.strip() == name:
        return row
    return next((i for i, item in enumerate(card.items) if item.name.strip() == name), None)


def finish_redo(pending: _Pending, finished: JobState) -> None:
    card = find_card(bpy.context.blend_data, pending.tree, pending.node, WF_CreateNodePart)
    if not _ended(card, pending, finished):
        return
    images = pending.run.result[0]
    if pending.redo is None:
        set_images(card, images)
    elif pending.redo == len(card.images):
        add_image(card, images[0])
    else:
        try:
            replace_image(card, pending.redo, images[0])
        except ValueError as error:
            card.error = str(error)
            return
    _undo_step(f"Redo {card.part}")


def _undo_step(message: str) -> None:
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=message)


class _RunOperator:
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    index: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None


class WF_CREATE_OT_generate_parts(_RunOperator, bpy.types.Operator):
    bl_idname = GENERATE_PARTS_ID
    bl_label = "Generate Parts"
    bl_description = "Let the AI draw each part alone and whole, in the pose of the image"

    # Play draws one variation of each part; 0 keeps the card's own count.
    variations: IntProperty(default=0, min=0, max=MAX_VARIATIONS, options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        parts = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeParts)
        if parts is None:
            self.report({"ERROR"}, "Pick a Parts card on the Create 3D canvas first.")
            return {"CANCELLED"}
        rows = [self.index] if self.index >= 0 else parts.chosen_rows()
        try:
            if not rows or any(not 0 <= row < len(parts.items) for row in rows):
                raise ValueError("Add or tick at least one part.")
            token, run, note = _start(context, parts, rows, self.variations or parts.variations)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        parts.run_token = token
        mark_stage(parts.id_data, Stage.PARTS)
        parts.error = ""
        names = tuple(parts.items[row].name.strip() for row in rows)
        pending = _Pending(token, parts.id_data.name, parts.name, tuple(rows), names, None, run)
        completion.watch(functools.partial(finish_parts, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Generating {len(rows)} part(s)")
        return {"FINISHED"}


class WF_CREATE_OT_redo_part(_RunOperator, bpy.types.Operator):
    bl_idname = REDO_PART_ID
    bl_label = "Redo"
    bl_description = "Draw this part again: one variation, all of them, or one more"

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodePart)
        if card is None:
            self.report({"ERROR"}, "Pick a Part card on the Create 3D canvas first.")
            return {"CANCELLED"}
        try:
            blocked = part_blocked(card)
            if blocked is not None:
                raise ValueError(blocked)
            # A card that is not blocked has its Parts row.
            parts, row = parts_row(card)
            # One past the last variation adds a new one.
            if self.index > len(card.images):
                raise ValueError(f"The Part card has no variation {self.index + 1}.")
            if self.index >= MAX_VARIATIONS:
                raise ValueError(f"A Part card holds up to {MAX_VARIATIONS} variations.")
            variations = 1 if self.index >= 0 else parts.variations
            token, run, note = _start(context, parts, [row], variations)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        card.error = ""
        redo = self.index if self.index >= 0 else None
        name = parts.items[row].name.strip()
        pending = _Pending(token, card.id_data.name, card.name, (row,), (name,), redo, run)
        completion.watch(functools.partial(finish_redo, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Drawing the {card.part} again")
        return {"FINISHED"}


classes = (WF_CREATE_OT_generate_parts, WF_CREATE_OT_redo_part)
