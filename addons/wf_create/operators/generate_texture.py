# Generate on the Texture card: export the newest mesh of the wired 3D card, let the worker paint
# it on the engine, and when the job ends hand the result to the texture service.
import functools
import random
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import StringProperty

from .. import completion, state
from ..canvas.cards import (
    GENERATE_TEXTURE_ID,
    WF_CreateNodeMesh,
    WF_CreateNodeTexture,
    card_mesh,
    image_source,
    texture_blocked,
    upstream,
    wired_image,
)
from ..canvas.tree import find_card, mark_stage
from ..core import contract
from ..core.flow import Stage
from ..core.graphs import SEED_LIMIT
from ..core.profiles import Profile
from ..core.texture_graph import TextureRequest
from ..runtime.generation import TextureResult
from ..runtime.jobs import JobState, Outcome
from ..services.importer import discard_imported
from ..services.texture import ExportCopy, apply_texture, export_copy, unwrapped_mesh
from .gltf import export_glb, import_glb


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    target: str
    export: ExportCopy
    run: state.Run[TextureResult]


def _painting_image(obj: bpy.types.Object, card: bpy.types.Node) -> Path:
    # The image that made the mesh, else the Image card wired before the 3D card.
    source = obj.get(contract.SOURCE_IMAGE_KEY)
    if isinstance(source, str) and source and Path(bpy.path.abspath(source)).is_file():
        return Path(bpy.path.abspath(source))
    mesh_card = upstream(card, WF_CreateNodeMesh)
    if mesh_card is None:
        raise ValueError("Wire the Texture card after a 3D card.")
    return image_source(wired_image(mesh_card))


def _export(context: bpy.types.Context, obj: bpy.types.Object, path: Path) -> ExportCopy:
    exported = export_copy(obj, context.scene)
    try:
        export_glb(context, exported.obj, path)
    finally:
        discard_imported([exported.obj])
    return exported


def _apply(context: bpy.types.Context, obj: bpy.types.Object, pending: _Pending) -> None:
    result = pending.run.result
    if result is None:
        raise RuntimeError("The engine finished without a result.")
    # Checked before the import, which would take the object out of Edit Mode.
    if obj.mode != "OBJECT":
        raise RuntimeError(f"{obj.name} was in Edit Mode; leave it and generate again.")
    unwrapped = None
    if result.glb is not None:
        # glTF splits vertices at UV seams; merging keeps the painted mesh closed.
        objects = import_glb(context, result.glb, context.scene, merge_vertices=True)
        unwrapped = unwrapped_mesh(objects)
    apply_texture(
        obj,
        result.maps,
        unwrapped,
        pending.export.centre,
        pending.export.fingerprint,
        context.blend_data.filepath,
    )


def finish_texture(pending: _Pending, finished: JobState) -> None:
    context = bpy.context
    card = find_card(context.blend_data, pending.tree, pending.node, WF_CreateNodeTexture)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    try:
        card.error = _outcome(context, pending, finished)
    finally:
        # The run folder holds the exported mesh and the engine's maps, copied or packed by now.
        shutil.rmtree(state.export_folder(pending.token), ignore_errors=True)


def _outcome(context: bpy.types.Context, pending: _Pending, finished: JobState) -> str:
    if finished.outcome is Outcome.CANCELLED:
        return ""
    if finished.outcome is not Outcome.DONE:
        return finished.error or "The texture failed without saying why."
    obj = context.blend_data.objects.get(pending.target)
    if obj is None or obj.type != "MESH":
        return f"{pending.target} is gone; nothing was painted."
    try:
        _apply(context, obj, pending)
    except (RuntimeError, ValueError, OSError) as error:
        return str(error)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Texture {obj.name}")
    return ""


class WF_CREATE_OT_generate_texture(bpy.types.Operator):
    bl_idname = GENERATE_TEXTURE_ID
    bl_label = "Generate"
    bl_description = (
        "Paint the newest mesh of the wired 3D card with the ticked maps on the local engine"
    )
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeTexture)
        if card is None:
            self.report({"ERROR"}, "Pick a Texture card on the Create 3D canvas first.")
            return {"CANCELLED"}
        obj = card_mesh(card)
        token = uuid.uuid4().hex
        try:
            reason = texture_blocked(card, obj)
            if reason is not None:
                raise ValueError(reason)
            request = TextureRequest(
                maps=card.maps(),
                size=int(card.size),
                seed=random.randrange(SEED_LIMIT),
                prefix=state.run_folder(token),
                unwrap=not obj.data.uv_layers,
            )
            image = _painting_image(obj, card) if request.needs_image else None
            profile = Profile(context.window_manager.wf_create.profile)
            if state.job_running():
                raise RuntimeError("Another engine task is already running.")
            # Each run uploads its mesh under its own name, so the engine never reuses a cached one.
            mesh_file = state.export_folder(token) / f"{token}.glb"
            exported = _export(context, obj, mesh_file)
            run, note = state.start_texture(request, mesh_file, image, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            shutil.rmtree(state.export_folder(token), ignore_errors=True)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        mark_stage(card.id_data, Stage.TEXTURE)
        card.error = ""
        pending = _Pending(token, card.id_data.name, card.name, obj.name, exported, run)
        completion.watch(functools.partial(finish_texture, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Painting {obj.name}")
        return {"FINISHED"}
