# Puts the images of a generated part on its Part card: one card per Parts row, created and wired
# from the Parts card the first time, with the rest of the flow after it (Views, 3D, Texture),
# refreshed in place afterwards. Play also adds the Parts card itself, or drops it when the image
# has nothing to take apart.
from collections.abc import Sequence
from pathlib import Path

import bpy

PART_CARD_ID = "WF_CreateNodePart"
IMAGE_CARD_ID = "WF_CreateNodeImage"
PARTS_CARD_ID = "WF_CreateNodeParts"
MESH_CARD_ID = "WF_CreateNodeMesh"
TEXTURE_CARD_ID = "WF_CreateNodeTexture"
# The cards each new part flows into, left to right.
FLOW_CARD_IDS = ("WF_CreateNodeViews", MESH_CARD_ID, TEXTURE_CARD_ID)
_GAP = 60.0
_STACK_GAP = 40.0
# A card not drawn yet has no size; this is about the height of a Part card with its big preview.
_CARD_HEIGHT = 560.0


def show_part(
    tree: bpy.types.NodeTree, parts: bpy.types.Node, row: int, images: list[Path]
) -> bpy.types.Node:
    item = parts.items[row]
    card = part_card(tree, item.card)
    if card is None or _wired_elsewhere(card, parts):
        top = _next_slot(tree, parts)
        card = tree.nodes.new(PART_CARD_ID)
        card.location = (parts.location.x + parts.width + _GAP, top)
        item.card = card.uid
        add_flow(tree, card)
    if not card.inputs[0].links:
        tree.links.new(parts.outputs[0], card.inputs[0])
    card.part = item.name.strip()
    set_images(card, images)
    return card


def add_flow(tree: bpy.types.NodeTree, source: bpy.types.Node) -> list[bpy.types.Node]:
    # Views, 3D and Texture cards in a row to the right of the source card, wired in order.
    made = []
    for idname in FLOW_CARD_IDS:
        card = tree.nodes.new(idname)
        card.location = (source.location.x + source.width + _GAP, source.location.y)
        tree.links.new(source.outputs[0], card.inputs[0])
        made.append(card)
        source = card
    return made


def take_apart(tree: bpy.types.NodeTree) -> list[bpy.types.Node]:
    # Play starts from an image: each Image card that feeds nothing gets a Parts card, or in place
    # of the 3D and Texture cards a new canvas starts with, as long as they have made nothing yet.
    made = []
    for image in [node for node in tree.nodes if node.bl_idname == IMAGE_CARD_ID]:
        if not needs_parts(image):
            continue
        flow = _untouched_flow(image)
        if flow:
            location = tuple(flow[0].location)
        else:
            location = (image.location.x + image.width + _GAP, image.location.y)
        for card in flow:
            tree.nodes.remove(card)
        parts = tree.nodes.new(PARTS_CARD_ID)
        parts.location = location
        # A flow Play starts draws one version of each part; the user's own cards keep theirs.
        parts.variations = 1
        tree.links.new(image.outputs[0], parts.inputs[0])
        made.append(parts)
    return made


def keep_whole(tree: bpy.types.NodeTree, parts: bpy.types.Node) -> None:
    # Nothing to take apart: the Parts card goes and the image flows whole into Views, 3D, Texture.
    links = parts.inputs[0].links
    image = links[0].from_node if links else None
    tree.nodes.remove(parts)
    if image is not None and image.bl_idname == IMAGE_CARD_ID and not image.outputs[0].links:
        add_flow(tree, image)


def needs_parts(image: bpy.types.Node) -> bool:
    # An image whose flow already ran, or that already feeds a Parts card, is left as it is.
    if not image.image_path:
        return False
    return not image.outputs[0].links or bool(_untouched_flow(image))


def _untouched_flow(image: bpy.types.Node) -> list[bpy.types.Node]:
    # The image's 3D card with nothing made yet and its Texture card, when they are all it feeds.
    links = image.outputs[0].links
    if len(links) != 1 or links[0].to_node.bl_idname != MESH_CARD_ID:
        return []
    mesh = links[0].to_node
    if mesh.last_mesh is not None:
        return []
    after = [link.to_node for link in mesh.outputs[0].links]
    if any(card.bl_idname != TEXTURE_CARD_ID for card in after):
        return []
    return [mesh, *after]


def set_images(card: bpy.types.Node, images: Sequence[Path]) -> None:
    card.images.clear()
    for path in images:
        card.images.add().path = str(path)
    card.chosen = 0


def _next_slot(tree: bpy.types.NodeTree, parts: bpy.types.Node) -> float:
    # Part cards stack under each other to the right of their Parts card, with no holes.
    cards = [card for item in parts.items if (card := part_card(tree, item.card)) is not None]
    if not cards:
        return parts.location.y
    lowest = min(cards, key=lambda card: card.location.y - _height(card))
    return lowest.location.y - _height(lowest) - _STACK_GAP


def _height(card: bpy.types.Node) -> float:
    return card.dimensions.y or _CARD_HEIGHT


def add_image(card: bpy.types.Node, path: Path) -> None:
    card.images.add().path = str(path)
    card.chosen = len(card.images) - 1


def replace_image(card: bpy.types.Node, index: int, path: Path) -> None:
    if not 0 <= index < len(card.images):
        raise ValueError(f"The Part card has no variation {index + 1}.")
    card.images[index].path = str(path)


def part_card(tree: bpy.types.NodeTree, uid: str) -> bpy.types.Node | None:
    if not uid:
        return None
    return next(
        (node for node in tree.nodes if node.bl_idname == PART_CARD_ID and node.uid == uid), None
    )


def _wired_elsewhere(card: bpy.types.Node, parts: bpy.types.Node) -> bool:
    return any(link.from_node != parts for link in card.inputs[0].links)
