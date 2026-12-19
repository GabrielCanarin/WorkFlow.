# The Create 3D canvas: one node tree per .blend, made of cards wired together.
import bpy
from bpy.props import IntProperty

from ..core.flow import Stage, read_stage
from .cards import TREE_ID, WF_CreateNodeImage, WF_CreateNodeMesh, WF_CreateNodeTexture

CANVAS_NAME = "Create 3D"
_IMAGE_LOCATION = (-340.0, 0.0)
_MESH_LOCATION = (60.0, 0.0)
_TEXTURE_OFFSET = (340.0, 0.0)


class WF_CreateTree(bpy.types.NodeTree):
    bl_idname = TREE_ID
    bl_label = "Create 3D"
    bl_description = "Canvas of the Create 3D stage: from an image to a 3D model"
    bl_icon = "MESH_MONKEY"

    last_stage: IntProperty(
        name="Last Stage",
        description="The card type that ran last, by Play or by hand; Next Step runs the one after",
        default=-1,
    )


def mark_stage(tree: bpy.types.NodeTree, stage: Stage) -> None:
    tree.last_stage = stage


def last_stage(tree: bpy.types.NodeTree) -> Stage | None:
    return read_stage(tree.last_stage)


def find_canvas(blend_data: bpy.types.BlendData) -> bpy.types.NodeTree | None:
    return next((tree for tree in blend_data.node_groups if tree.bl_idname == TREE_ID), None)


def find_card(
    blend_data: bpy.types.BlendData, tree_name: str, node_name: str, kind: type
) -> bpy.types.Node | None:
    # Buttons pass names, never datablocks: an undo may free the tree between draw and click.
    tree = blend_data.node_groups.get(tree_name) if tree_name else find_canvas(blend_data)
    if tree is None or tree.bl_idname != TREE_ID:
        return None
    node = tree.nodes.get(node_name)
    return node if isinstance(node, kind) else None


def paste_card(tree: bpy.types.NodeTree) -> bpy.types.Node | None:
    # The active Image card, else the first selected one, else the first one.
    active = tree.nodes.active
    if isinstance(active, WF_CreateNodeImage):
        return active
    first = None
    for node in tree.nodes:
        if not isinstance(node, WF_CreateNodeImage):
            continue
        if node.select:
            return node
        first = first or node
    return first


_TEXTURE_CARD_ADDED = "wf_texture_card_added"


def ensure_canvas(blend_data: bpy.types.BlendData) -> bpy.types.NodeTree:
    tree = find_canvas(blend_data)
    if tree is None:
        tree = blend_data.node_groups.new(CANVAS_NAME, TREE_ID)
        # The canvas may be shown by no editor at save time; the fake user keeps it in the file.
        tree.use_fake_user = True
        image = tree.nodes.new(WF_CreateNodeImage.bl_idname)
        image.location = _IMAGE_LOCATION
        mesh = tree.nodes.new(WF_CreateNodeMesh.bl_idname)
        mesh.location = _MESH_LOCATION
        tree.links.new(image.outputs[0], mesh.inputs[0])
    _ensure_texture_card(tree)
    return tree


def _ensure_texture_card(tree: bpy.types.NodeTree) -> None:
    # Canvases saved before the Texture card existed gain one after their first 3D card, once,
    # so a card the user deleted stays deleted.
    if tree.get(_TEXTURE_CARD_ADDED):
        return
    tree[_TEXTURE_CARD_ADDED] = True
    if any(isinstance(node, WF_CreateNodeTexture) for node in tree.nodes):
        return
    mesh = next((node for node in tree.nodes if isinstance(node, WF_CreateNodeMesh)), None)
    if mesh is None:
        return
    texture = tree.nodes.new(WF_CreateNodeTexture.bl_idname)
    texture.location = (mesh.location.x + _TEXTURE_OFFSET[0], mesh.location.y + _TEXTURE_OFFSET[1])
    tree.links.new(mesh.outputs[0], texture.inputs[0])


classes = (WF_CreateTree,)
