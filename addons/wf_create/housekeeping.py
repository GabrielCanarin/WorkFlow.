# Keeps the project lean and the engine's leftovers short lived: on save the images the project
# needs are copied beside the .blend and textures of deleted meshes go to the temporary folder; on
# load, variations whose files are gone leave their cards; at start, week old leftovers are deleted.
from pathlib import Path

import bpy

from . import state
from .canvas.cards import TREE_ID
from .core.engine_location import pasted_image_path, temporary_folder
from .runtime.cleanup import delete_expired, move_to_temporary
from .services.keep_files import keep_references, leftover_textures, prune_missing

# Let Blender finish opening before touching the disk.
_CLEANUP_DELAY_SECONDS = 10.0


def _canvases() -> list[bpy.types.NodeTree]:
    return [tree for tree in bpy.data.node_groups if tree.bl_idname == TREE_ID]


def temporary_roots() -> list[Path]:
    root = state.engine_root()
    return [
        state.engine_paths().output / "wf_create",
        pasted_image_path(root, "_").parent,
        temporary_folder(root),
    ]


def _saved_path(args: tuple) -> Path | None:
    # Blender passes the path being written; an unsaved file has none yet.
    path = next((arg for arg in args if isinstance(arg, str) and arg), bpy.data.filepath)
    return Path(path) if path else None


@bpy.app.handlers.persistent
def before_save(*args: object) -> None:
    blend = _saved_path(args)
    if blend is None:
        return
    for tree in _canvases():
        keep_references(tree, blend, temporary_roots())


@bpy.app.handlers.persistent
def after_save(*args: object) -> None:
    blend = _saved_path(args)
    if blend is None:
        return
    for folder in leftover_textures(blend):
        move_to_temporary(folder, temporary_folder(state.engine_root()))


@bpy.app.handlers.persistent
def after_load(*_args: object) -> None:
    for tree in _canvases():
        prune_missing(tree)


def clean_up() -> None:
    delete_expired(temporary_roots())


_HANDLERS = (
    (bpy.app.handlers.save_pre, before_save),
    (bpy.app.handlers.save_post, after_save),
    (bpy.app.handlers.load_post, after_load),
)


def register() -> None:
    for handlers, handler in _HANDLERS:
        if handler not in handlers:
            handlers.append(handler)
    if not bpy.app.timers.is_registered(clean_up):
        bpy.app.timers.register(clean_up, first_interval=_CLEANUP_DELAY_SECONDS)


def unregister() -> None:
    for handlers, handler in _HANDLERS:
        if handler in handlers:
            handlers.remove(handler)
    if bpy.app.timers.is_registered(clean_up):
        bpy.app.timers.unregister(clean_up)
