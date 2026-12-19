# Keeps in the project what it needs once the engine's files are gone: on save, the chosen image of
# each part and each pasted image are copied beside the .blend; textures of meshes no longer in any
# scene are found to be moved out; and variations whose files were deleted leave their Part card.
import shutil
from collections.abc import Sequence
from pathlib import Path

import bpy

from ..core.keep import REFERENCE_DIRECTORY, is_inside, kept_name, made_textures
from ..core.texture_files import TEXTURE_DIRECTORY

_RELATIVE = "//"


def keep_references(tree: bpy.types.NodeTree, blend_path: Path, temporary: Sequence[Path]) -> int:
    folder = blend_path.parent / REFERENCE_DIRECTORY
    kept = 0
    for card in tree.nodes:
        holder = _image_holder(card)
        if holder is None:
            continue
        owner, key, name = holder
        stored = getattr(owner, key)
        path = Path(bpy.path.abspath(stored))
        if not path.is_file() or not _needs_copy(stored, path, folder, temporary):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        taken = {entry.name for entry in folder.iterdir()}
        target = folder / kept_name(name or path.stem, path.suffix, taken)
        shutil.copy2(path, target)
        _restamp(tree, path, target)
        setattr(owner, key, f"{_RELATIVE}{REFERENCE_DIRECTORY}/{target.name}")
        kept += 1
    return kept


def _image_holder(card: bpy.types.Node) -> tuple[bpy.types.bpy_struct, str, str] | None:
    # The property that holds the card's image the project keeps, and the name to keep it under.
    if card.bl_idname == "WF_CreateNodeImage":
        return card, "image_path", ""
    if card.bl_idname == "WF_CreateNodePart" and 0 <= card.chosen < len(card.images):
        return card.images[card.chosen], "path", card.part
    return None


def _needs_copy(stored: str, path: Path, folder: Path, temporary: Sequence[Path]) -> bool:
    if any(is_inside(path, root) for root in temporary):
        return True
    # A kept image of another .blend: saving it elsewhere would leave the relative path dangling.
    return stored.startswith(_RELATIVE) and not is_inside(path, folder)


def _restamp(tree: bpy.types.NodeTree, old: Path, new: Path) -> None:
    # Views remember the image they were drawn from; the kept copy is that same image.
    for card in tree.nodes:
        if card.bl_idname != "WF_CreateNodeViews":
            continue
        for slot in card.views:
            reference, _, source = slot.made_from.partition("|")
            if source == str(old):
                slot.made_from = f"{reference}|{new}"


def prune_missing(tree: bpy.types.NodeTree) -> None:
    for card in tree.nodes:
        if card.bl_idname != "WF_CreateNodePart":
            continue
        chosen = card.chosen
        for index in reversed(range(len(card.images))):
            if Path(bpy.path.abspath(card.images[index].path)).is_file():
                continue
            card.images.remove(index)
            if index < chosen:
                chosen -= 1
        card.chosen = min(max(chosen, 0), max(len(card.images) - 1, 0))


def leftover_textures(blend_path: Path) -> list[Path]:
    root = blend_path.parent / TEXTURE_DIRECTORY
    if not root.is_dir():
        return []
    used = _used_image_files()
    leftovers = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        files = [entry.name for entry in folder.iterdir()]
        if not made_textures(folder.name, files):
            continue
        if not any(is_inside(path, folder) for path in used):
            leftovers.append(folder)
    return leftovers


def _used_image_files() -> list[Path]:
    # By the images the meshes in a scene paint with, so renaming a mesh keeps its textures.
    paths = []
    for obj in bpy.data.objects:
        if not obj.users_scene:
            continue
        for slot in obj.material_slots:
            material = slot.material
            if material is None or material.node_tree is None:
                continue
            for node in material.node_tree.nodes:
                image = getattr(node, "image", None)
                if image is not None and image.filepath:
                    paths.append(Path(bpy.path.abspath(image.filepath, library=image.library)))
    return paths
