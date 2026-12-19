# Generate on the 3D card: the worker runs the engine; when the job ends, the completion timer
# imports the GLB here on the main thread and hands the objects to the importer service.
import functools
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty

from .. import completion, state
from ..canvas.cards import (
    GENERATE_ID,
    WF_CreateNodeMesh,
    WF_CreateNodeViews,
    image_source,
    removes_background,
    wired_image,
)
from ..canvas.tree import find_card, mark_stage
from ..core.flow import Stage
from ..core.graphs import SEED_LIMIT, MeshRequest
from ..core.profiles import Profile
from ..core.refine import REFINER_KEY, Refiner, tore
from ..core.sides import View, ordered
from ..runtime.generation import MeshResult, Shaped
from ..runtime.jobs import JobState, Outcome
from ..services.importer import MeshPlacement, discard_imported, place_mesh
from ..services.mesh_data import tunnels
from ..services.transparency import has_transparency
from .gltf import import_glb


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    scene: str
    placement: MeshPlacement
    run: state.Run[MeshResult]


def _removes_background(image: bpy.types.Node, path: Path) -> bool:
    # A missing file is reported by the engine checks with a clearer message.
    wanted = removes_background(image)
    if not wanted or not path.is_file():
        return wanted
    return not has_transparency(path)


def _views(image: bpy.types.Node) -> tuple[tuple[View, ...], tuple[Path, ...]]:
    # The sides and their files in walking order, the pose first; one plain image has no sides.
    path = image_source(image)
    if not isinstance(image, WF_CreateNodeViews):
        return (), (path,)
    found = dict(image.ready_views())
    if not found:
        return (), (path,)
    found[View(image.reference)] = str(path)
    views = ordered(list(found))
    return views, tuple(Path(bpy.path.abspath(found[view])) for view in views)


def _placement(context: bpy.types.Context, card: bpy.types.Node, path: Path) -> MeshPlacement:
    x, y, _ = context.scene.cursor.location
    return MeshPlacement(path, card.target_height, (x, y, 0.0))


TORN_WARNING = "Refining with {} punched holes in this mesh, so it was kept unrefined."


def _import_mesh(
    context: bpy.types.Context, card: bpy.types.Node, scene: bpy.types.Scene, pending: _Pending
) -> tuple[bpy.types.Object, str | None]:
    result = pending.run.result
    if result is None:
        raise RuntimeError("The engine finished without a result.")
    objects = import_glb(context, result.glb, scene)
    warning, refiner = result.warning, result.refiner
    unrefined = _import_unrefined(context, result.unrefined, scene)
    if unrefined is not None:
        if tore(_tunnels(unrefined), _tunnels(objects)):
            discard_imported(objects)
            objects, warning, refiner = unrefined, TORN_WARNING.format(refiner.label), None
        else:
            discard_imported(unrefined)
    generated = place_mesh(objects, card, scene, pending.placement)
    if refiner is not None:
        generated[REFINER_KEY] = refiner.value
    return generated, warning


def _import_unrefined(
    context: bpy.types.Context, path: Path | None, scene: bpy.types.Scene
) -> list[bpy.types.Object] | None:
    # Only for the tear check: if it cannot be read, the refined mesh is kept unchecked.
    if path is None:
        return None
    try:
        return import_glb(context, path, scene)
    except RuntimeError:
        return None


def _tunnels(objects: list[bpy.types.Object]) -> int:
    return tunnels([obj.data for obj in objects if obj.type == "MESH"])


def finish_generation(pending: _Pending, finished: JobState) -> None:
    context = bpy.context
    card = find_card(context.blend_data, pending.tree, pending.node, WF_CreateNodeMesh)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return
    if finished.outcome is not Outcome.DONE:
        card.error = finished.error or "The generation failed without saying why."
        return
    scene = context.blend_data.scenes.get(pending.scene) or context.scene
    try:
        generated, warning = _import_mesh(context, card, scene, pending)
    except (RuntimeError, ValueError, OSError) as error:
        card.error = str(error)
        return
    card.last_mesh = generated
    card.error = warning or ""
    _keep_shaped(card, None)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Generate {generated.name}")


def finish_shape(pending: _Pending, run: state.Run[Shaped], finished: JobState) -> None:
    card = find_card(bpy.context.blend_data, pending.tree, pending.node, WF_CreateNodeMesh)
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return
    if finished.outcome is not Outcome.DONE or run.result is None:
        card.error = finished.error or "The generation failed without saying why."
        return
    _keep_shaped(card, run.result)


def _keep_shaped(card: bpy.types.Node, shaped: Shaped | None) -> None:
    kept = card.shaped
    kept.glb = str(shaped.glb) if shaped else ""
    kept.crop = str(shaped.crop) if shaped else ""
    kept.refiner = shaped.refiner.value if shaped else ""
    kept.source = str(shaped.source) if shaped and shaped.source else ""
    kept.fallback = str(shaped.fallback) if shaped else ""


def _kept_shape(card: bpy.types.Node) -> Shaped:
    kept = card.shaped
    if not kept.glb or not Path(kept.glb).is_file():
        raise ValueError("Shape the mesh on this 3D card first.")
    return Shaped(
        Path(kept.glb),
        Path(kept.crop),
        Refiner(kept.refiner),
        Path(kept.source) if kept.source else None,
        Path(kept.fallback),
    )


class WF_CREATE_OT_generate(bpy.types.Operator):
    bl_idname = GENERATE_ID
    bl_label = "Generate"
    bl_description = "Turn the connected image into a new mesh on the local engine"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    # Play shapes every 3D card before refining any, each in its own job, so each model loads
    # once and a pause loses only the step it stopped.
    step: EnumProperty(
        items=(
            ("ALL", "All", "Shape and refine"),
            ("SHAPE", "Shape", "Shape the mesh and keep it on the card for its refine"),
            ("REFINE", "Refine", "Refine the mesh the card shaped"),
        ),
        default="ALL",
        options={"HIDDEN", "SKIP_SAVE"},
    )
    free_first: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeMesh)
        if card is None:
            self.report({"ERROR"}, "Pick a 3D card on the Create 3D canvas first.")
            return {"CANCELLED"}
        try:
            image = wired_image(card)
            views, paths = _views(image)
            path = paths[0]
            profile = Profile(context.window_manager.wf_create.profile)
            token = uuid.uuid4().hex
            request = MeshRequest(
                remove_background=_removes_background(image, path),
                final_faces=card.final_faces,
                seed=random.randrange(SEED_LIMIT),
                prefix=state.run_folder(token),
                profile=profile,
                refine=card.refine,
                views=views,
            )
            step = self.step if card.refine else "ALL"
            if step == "SHAPE":
                run, note = state.start_shape(request, path, profile, token, paths[1:])
            elif step == "REFINE":
                shaped = _kept_shape(card)
                run, note = state.start_refine(
                    request, path, shaped, profile, token, free=self.free_first
                )
            else:
                run, note = state.start_generation(request, path, profile, token, paths[1:])
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        mark_stage(card.id_data, Stage.MESH)
        card.error = ""
        placement = _placement(context, card, path)
        pending = _Pending(token, card.id_data.name, card.name, context.scene.name, placement, run)
        if step == "SHAPE":
            completion.watch(functools.partial(finish_shape, pending, run))
        else:
            completion.watch(functools.partial(finish_generation, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Generating a 3D model from {path.name}")
        return {"FINISHED"}
