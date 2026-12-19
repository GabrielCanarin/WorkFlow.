# Small edits on the Parts and Part cards: add and remove rows, choose a variation, open one in
# the system image viewer.
import bpy
from bpy.props import IntProperty, StringProperty

from ..canvas.cards import (
    ADD_PART_ID,
    CHOOSE_PART_IMAGE_ID,
    OPEN_PART_IMAGE_ID,
    REMOVE_PART_ID,
    WF_CreateNodePart,
    WF_CreateNodeParts,
)
from ..canvas.tree import find_card


class _CardEdit:
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    card_kind: type = WF_CreateNodeParts

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    index: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})

    def card(self, context: bpy.types.Context) -> bpy.types.Node | None:
        card = find_card(context.blend_data, self.tree_name, self.node_name, self.card_kind)
        if card is None:
            self.report({"ERROR"}, "The card is gone.")
        return card

    def row(self, context: bpy.types.Context) -> bpy.types.Node | None:
        card = self.card(context)
        if card is None:
            return None
        if not 0 <= self.index < len(card.items):
            self.report({"ERROR"}, f"The Parts card has no row {self.index + 1}.")
            return None
        return card


class WF_CREATE_OT_add_part(_CardEdit, bpy.types.Operator):
    bl_idname = ADD_PART_ID
    bl_label = "Add Part"
    bl_description = "Add an empty row for one more part"

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.card(context)
        if card is None:
            return {"CANCELLED"}
        card.add_part()
        return {"FINISHED"}


class WF_CREATE_OT_remove_part(_CardEdit, bpy.types.Operator):
    bl_idname = REMOVE_PART_ID
    bl_label = "Remove Part"
    bl_description = "Remove this row; its Part card stays on the canvas"

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.row(context)
        if card is None:
            return {"CANCELLED"}
        card.items.remove(self.index)
        return {"FINISHED"}


class WF_CREATE_OT_choose_part_image(_CardEdit, bpy.types.Operator):
    bl_idname = CHOOSE_PART_IMAGE_ID
    bl_label = "Choose"
    bl_description = "Send this variation on to the cards wired after this one"
    card_kind = WF_CreateNodePart

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.card(context)
        if card is None:
            return {"CANCELLED"}
        if not 0 <= self.index < len(card.images):
            self.report({"ERROR"}, f"The Part card has no variation {self.index + 1}.")
            return {"CANCELLED"}
        card.chosen = self.index
        return {"FINISHED"}


def open_file(path: str) -> None:
    bpy.ops.wm.path_open(filepath=path)


class WF_CREATE_OT_open_part_image(_CardEdit, bpy.types.Operator):
    bl_idname = OPEN_PART_IMAGE_ID
    bl_label = "Open Image"
    bl_description = "Open this variation full size in the system image viewer"
    bl_options = {"REGISTER", "INTERNAL"}
    card_kind = WF_CreateNodePart

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.card(context)
        if card is None:
            return {"CANCELLED"}
        if not 0 <= self.index < len(card.images):
            self.report({"ERROR"}, f"The Part card has no variation {self.index + 1}.")
            return {"CANCELLED"}
        try:
            open_file(bpy.path.abspath(card.images[self.index].path))
        except RuntimeError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


classes = (
    WF_CREATE_OT_add_part,
    WF_CREATE_OT_remove_part,
    WF_CREATE_OT_choose_part_image,
    WF_CREATE_OT_open_part_image,
)
