import os
import re
import threading

import bpy
import pytest
from blend_builders import export_glb, save_image
from engine_doubles import FakeSession, install_fake_engine
from fake_comfy import PROMPT_ID, event
from mathutils import Vector

from wf_create import completion, state
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.graphs import MeshRequest, image_to_mesh
from wf_create.core.profiles import Profile
from wf_create.core.refine import Refiner, refine_graph
from wf_create.operators import generate as generate_operator
from wf_create.operators.generate import WF_CREATE_OT_generate
from wf_create.runtime.generation import OUT_OF_MEMORY, MeshResult
from wf_create.runtime.jobs import Outcome

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    mesh = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    picture = save_image(tmp_path / "shark.png", 10, 20, white_rows=range(5, 15))
    image.image_path = str(picture)
    # The phase 2 tests serve one graph; refinement has its own tests below.
    mesh.refine = False
    return image, mesh


@pytest.fixture
def engine(registered, monkeypatch, fake_comfy):
    install_fake_engine(registered)
    session = FakeSession(port=fake_comfy.port)
    monkeypatch.setattr(state, "session", session)
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    return session


def serve_result(fake_comfy) -> None:
    request = MeshRequest(True, 30_000, 1, "wf_create/run/", Profile.LIGHT)
    graph = image_to_mesh(request)
    folder = fake_comfy.output_root / "wf_create" / "run"
    folder.mkdir(parents=True)
    export_glb(folder / "mesh_00001_.glb", [(0.0, 0.0, 1.0)])
    export_glb(folder / "coarse_00001_.glb", [(0.0, 0.0, 1.0)])
    export_glb(folder / "fallback_00001_.glb", [(0.0, 0.0, 1.0)])
    save_image(folder / "crop_00001_.png", 4, 4)

    def saved(name: str) -> dict:
        return {"filename": name, "subfolder": "wf_create/run", "type": "output"}

    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": {
            graph.mesh_node: {"3d": [saved("mesh_00001_.glb")]},
            graph.crop_node: {"images": [saved("crop_00001_.png")]},
        },
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


def finish_job() -> None:
    state.job.join(10)
    completion.poll()


def created_meshes() -> list[bpy.types.Object]:
    return [obj for obj in bpy.data.objects if obj.get("wf_stage") == "create"]


def test_generate_refuses_when_core_models_are_missing(canvas, registered):
    install_fake_engine(registered, finished=False)
    _, mesh = canvas

    with pytest.raises(RuntimeError, match="not finished"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()
    assert mesh.run_token == ""


def test_generate_refuses_when_the_engine_is_not_installed(canvas):
    _, mesh = canvas

    with pytest.raises(RuntimeError, match="not installed"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()


def test_generate_refuses_when_the_image_is_missing(canvas, engine):
    image, mesh = canvas
    image.image_path = "/nowhere/shark.png"

    with pytest.raises(RuntimeError, match=r"image file is missing.*shark\.png"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()
    assert not engine.started


def test_generate_refuses_a_card_without_an_image_card(canvas, engine):
    _, mesh = canvas
    mesh.id_data.links.clear()

    with pytest.raises(RuntimeError, match="Connect an Image card"):
        bpy.ops.wf_create.generate(node_name=mesh.name)

    assert not state.job_running()


def test_generate_starts_one_job_and_refuses_a_second(canvas, registered, monkeypatch):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(release=release))
    _, mesh = canvas

    first = bpy.ops.wf_create.generate(node_name=mesh.name)
    with pytest.raises(RuntimeError, match="already running"):
        bpy.ops.wf_create.generate(node_name=mesh.name)
    running = state.job_running()
    bpy.ops.wf_create.cancel_generation(node_name=mesh.name)
    finish_job()

    assert first == {"FINISHED"}
    assert running
    assert not created_meshes()


def test_generate_marks_the_card_with_a_run_token(canvas, registered, monkeypatch):
    install_fake_engine(registered)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(release=release))
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    token = mesh.run_token
    running = state.generation_running(token)
    state.job.cancel()
    finish_job()

    assert re.fullmatch(r"[0-9a-f]{32}", token)
    assert running
    assert mesh.run_token == ""


def test_a_generation_never_imports_into_another_file(canvas, engine, fake_comfy, monkeypatch):
    serve_result(fake_comfy)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port, release=release))
    _, mesh = canvas
    bpy.ops.wf_create.generate(node_name=mesh.name)

    bpy.ops.wm.read_homefile(use_empty=True)
    ensure_canvas(bpy.data)
    release.set()
    finish_job()

    assert state.job.snapshot().outcome is Outcome.DONE
    assert not created_meshes()


def test_cancel_generation_leaves_a_job_that_is_not_the_cards_generation(canvas):
    _, mesh = canvas
    mesh.run_token = "0" * 32
    release = threading.Event()
    seen: list[bool] = []

    def install(report, cancelled) -> None:
        release.wait(5)
        seen.append(cancelled())

    state.job.start(install)
    with pytest.raises(RuntimeError, match="No generation"):
        bpy.ops.wf_create.cancel_generation(node_name=mesh.name)
    release.set()
    state.job.join(5)

    assert seen == [False]


def test_cancel_interrupts_and_imports_nothing(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy)
    fake_comfy.after_script = "wait"
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    assert fake_comfy.queued.wait(10)
    bpy.ops.wf_create.cancel_generation(node_name=mesh.name)
    finish_job()

    assert fake_comfy.interrupts >= 1
    assert not created_meshes()
    assert (mesh.run_token, mesh.error) == ("", "")
    assert not state.job_running()


def test_a_cancel_once_the_engine_finished_imports_nothing(
    canvas, engine, fake_comfy, monkeypatch, tmp_path
):
    serve_result(fake_comfy)
    folder = fake_comfy.output_root / "wf_create" / "run"
    result = MeshResult(folder / "mesh_00001_.glb", folder / "crop_00001_.png")

    def finished_then_cancelled(*arguments: object, **options: object) -> MeshResult:
        state.job.cancel()
        return result

    monkeypatch.setattr(state, "run_mesh", finished_then_cancelled)
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert state.job.snapshot().outcome is Outcome.CANCELLED
    assert not created_meshes()
    assert mesh.error == ""


def test_start_generation_returns_the_note_about_vanished_reused_models(
    canvas, engine, fake_comfy, monkeypatch, tmp_path
):
    serve_result(fake_comfy)
    monkeypatch.setattr(state.installer, "validate_reused", lambda paths: ["birefnet"])
    request = MeshRequest(True, 30_000, 1, "wf_create/run/", Profile.LIGHT)

    run, note = state.start_generation(request, tmp_path / "shark.png", Profile.LIGHT, "a" * 32)
    state.job.join(10)

    assert "birefnet" in note
    assert run.result is not None


def test_generate_end_to_end_with_the_fake_engine(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy)
    _, mesh = canvas
    bpy.context.scene.cursor.location = (2.0, 3.0, 0.9)

    result = bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert result == {"FINISHED"}
    assert engine.started
    [generated] = created_meshes()
    assert generated.name == "Shark"
    assert [item.name for item in generated.users_collection] == ["High Poly"]
    assert "High Poly" in bpy.context.scene.collection.children
    assert generated.dimensions.z == pytest.approx(1.0)
    assert tuple(generated.location) == pytest.approx((2.0, 3.0, 0.0))
    assert generated["wf_source_image"] == str(tmp_path / "shark.png")
    assert (generated.hide_viewport, generated.hide_render) == (False, False)
    assert (mesh.run_token, mesh.error) == ("", "")
    prompt = fake_comfy.prompts[0]["prompt"]
    prefixes = {
        node["inputs"]["filename_prefix"]
        for node in prompt.values()
        if "filename_prefix" in node["inputs"]
    }
    assert len(prefixes) == 2
    assert all(re.fullmatch(r"wf_create/[0-9a-f]{32}/(mesh|crop)", item) for item in prefixes)


def queued_classes(fake_comfy) -> set[str]:
    return {node["class_type"] for node in fake_comfy.prompts[0]["prompt"].values()}


def test_generate_skips_background_removal_for_a_transparent_image(
    canvas, engine, fake_comfy, tmp_path
):
    serve_result(fake_comfy)
    image, mesh = canvas
    image.image_path = str(save_image(tmp_path / "cutout.png", 10, 20, range(5, 15), 0.0))

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "RemoveBackground" not in queued_classes(fake_comfy)
    assert "InvertMask" in queued_classes(fake_comfy)


@pytest.mark.parametrize("background_alpha", [None, 1.0])
def test_generate_removes_the_background_of_an_opaque_image(
    canvas, engine, fake_comfy, tmp_path, background_alpha
):
    serve_result(fake_comfy)
    image, mesh = canvas
    image.image_path = str(
        save_image(tmp_path / "photo.png", 10, 20, range(5, 15), background_alpha)
    )

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "RemoveBackground" in queued_classes(fake_comfy)


def test_generate_keeps_the_background_when_the_card_says_so(canvas, engine, fake_comfy):
    serve_result(fake_comfy)
    image, mesh = canvas
    image.remove_background = False

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert "RemoveBackground" not in queued_classes(fake_comfy)


def test_two_generations_use_different_seeds(canvas, engine, fake_comfy, tmp_path):
    serve_result(fake_comfy)
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()
    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    seeds = [
        {node["inputs"]["seed"] for node in body["prompt"].values() if "seed" in node["inputs"]}
        for body in fake_comfy.prompts
    ]
    assert seeds[0] != seeds[1]


def test_a_second_generate_adds_a_visible_mesh_and_leaves_the_first_untouched(
    canvas, engine, fake_comfy
):
    serve_result(fake_comfy)
    _, mesh = canvas
    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()
    [first] = created_meshes()
    first.location = (9.0, 9.0, 0.0)

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    second = next(obj for obj in created_meshes() if obj != first)
    assert (first.name, second.name) == ("Shark", "Shark.001")
    assert tuple(first.location) == pytest.approx((9.0, 9.0, 0.0))
    assert [(obj.hide_viewport, obj.hide_render) for obj in (first, second)] == [
        (False, False),
        (False, False),
    ]
    assert [item.name for item in second.users_collection] == ["High Poly"]
    assert mesh.last_mesh == second


def test_generate_scales_to_the_3d_card_height_on_the_ground_at_the_cursor(
    canvas, engine, fake_comfy
):
    serve_result(fake_comfy)
    _, mesh = canvas
    mesh.target_height = 0.9
    bpy.context.scene.cursor.location = (4.0, 5.0, 1.0)

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    [generated] = created_meshes()
    bounds = [generated.matrix_world @ Vector(corner) for corner in generated.bound_box]
    assert generated.dimensions.z == pytest.approx(0.9)
    assert min(point.z for point in bounds) == pytest.approx(0.0)
    assert tuple(generated.location) == pytest.approx((4.0, 5.0, 0.0))


def test_generate_places_the_mesh_at_the_cursor_of_when_it_was_pressed(
    canvas, engine, fake_comfy, monkeypatch
):
    serve_result(fake_comfy)
    release = threading.Event()
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port, release=release))
    _, mesh = canvas
    bpy.context.scene.cursor.location = (4.0, 5.0, 0.0)
    bpy.ops.wf_create.generate(node_name=mesh.name)

    bpy.context.scene.cursor.location = (-7.0, -7.0, 0.0)
    mesh.target_height = 3.0
    release.set()
    finish_job()

    [generated] = created_meshes()
    assert tuple(generated.location) == pytest.approx((4.0, 5.0, 0.0))
    assert generated.dimensions.z == pytest.approx(1.0)


def test_generate_puts_the_engine_failure_on_the_card(canvas, engine, fake_comfy):
    fake_comfy.after_script = "wait"
    fake_comfy.script = [
        event(
            "execution_error",
            prompt_id=PROMPT_ID,
            node_id="2",
            node_type="Shape",
            exception_message="CUDA out of memory",
        )
    ]
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    assert mesh.error == OUT_OF_MEMORY
    assert mesh.run_token == ""
    assert not created_meshes()


def test_generate_supports_undo():
    assert "UNDO" in WF_CREATE_OT_generate.bl_options


def serve_refined(fake_comfy, profile: Profile, verdict: str) -> None:
    request = MeshRequest(True, 30_000, 1, "wf_create/run/", profile, refine=True)
    graph = image_to_mesh(request)
    judged = graph.judge_node is not None and verdict == "HARD"
    refiner = Refiner.DIRECT3D if judged else Refiner.HI3D
    refined = refine_graph(request, refiner, os.sep)
    folder = fake_comfy.output_root / "wf_create" / "run"
    folder.mkdir(parents=True)
    export_glb(folder / "mesh_00001_.glb", [(0.0, 0.0, 1.0)])
    export_glb(folder / "coarse_00001_.glb", [(0.0, 0.0, 1.0)])
    export_glb(folder / "fallback_00001_.glb", [(0.0, 0.0, 1.0)])
    export_glb(folder / "refined_00001_.glb", [(0.0, 0.0, 2.0)])
    save_image(folder / "crop_00001_.png", 4, 4)

    def saved(name: str) -> dict:
        return {"filename": name, "subfolder": "wf_create/run", "type": "output"}

    outputs = {
        graph.mesh_node: {"3d": [saved("mesh_00001_.glb")]},
        graph.crop_node: {"images": [saved("crop_00001_.png")]},
        graph.coarse_node: {"3d": [saved("coarse_00001_.glb")]},
        graph.fallback_node: {"3d": [saved("fallback_00001_.glb")]},
        refined.mesh_node: {"3d": [saved("refined_00001_.glb")]},
    }
    if graph.judge_node is not None:
        outputs[graph.judge_node] = {"text": [verdict]}
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": outputs,
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


@pytest.mark.parametrize(
    ("profile", "verdict", "refiner", "model"),
    [
        (Profile.STANDARD, "HARD", "direct3d", "Direct3DV3Decode"),
        (Profile.STANDARD, "ORGANIC", "hi3d", "Hi3DRefineMesh"),
        (Profile.LIGHT, "HARD", "hi3d", "Hi3DRefineMesh"),
    ],
)
def test_generate_refines_with_the_judged_refiner(  # noqa: PLR0913, PLR0917 - fixtures + case
    canvas, engine, fake_comfy, profile, verdict, refiner, model
):
    _, mesh = canvas
    mesh.refine = True
    bpy.context.window_manager.wf_create.profile = profile.value
    serve_refined(fake_comfy, profile, verdict)

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    _, second = (body["prompt"] for body in fake_comfy.prompts)
    assert model in {node["class_type"] for node in second.values()}
    assert len(fake_comfy.frees) == 1
    assert mesh.error == ""
    [generated] = created_meshes()
    assert generated["wf_refiner"] == refiner
    assert mesh.last_mesh == generated
    assert generated.dimensions.z == pytest.approx(1.0)


def test_generate_without_refine_marks_no_refiner(canvas, engine, fake_comfy):
    serve_result(fake_comfy)
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    [generated] = created_meshes()
    assert "wf_refiner" not in generated
    assert len(fake_comfy.prompts) == 1


def test_generate_keeps_the_unrefined_mesh_and_says_why_when_refining_fails(
    canvas, engine, fake_comfy
):
    _, mesh = canvas
    mesh.refine = True
    bpy.context.window_manager.wf_create.profile = Profile.LIGHT.value
    serve_refined(fake_comfy, Profile.LIGHT, "ORGANIC")
    del fake_comfy.history_entry["outputs"][
        refine_graph(
            MeshRequest(True, 30_000, 1, "wf_create/run/", Profile.LIGHT, refine=True),
            Refiner.HI3D,
            os.sep,
        ).mesh_node
    ]

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    [generated] = created_meshes()
    assert "wf_refiner" not in generated
    assert mesh.last_mesh == generated
    assert mesh.error.startswith("Refining with Hi3D failed, kept the unrefined mesh")


def test_generate_keeps_the_unrefined_mesh_when_refining_tore_it(
    canvas, engine, fake_comfy, monkeypatch
):
    _, mesh = canvas
    mesh.refine = True
    bpy.context.window_manager.wf_create.profile = Profile.LIGHT.value
    serve_refined(fake_comfy, Profile.LIGHT, "ORGANIC")
    counted = []
    monkeypatch.setattr(
        generate_operator, "tore", lambda before, after: counted.append((before, after)) or True
    )

    bpy.ops.wf_create.generate(node_name=mesh.name)
    finish_job()

    [generated] = created_meshes()
    assert counted == [(0, 0)]
    assert "wf_refiner" not in generated
    assert mesh.last_mesh == generated
    assert mesh.error == generate_operator.TORN_WARNING.format("Hi3D")
    assert not [obj for obj in bpy.data.objects if obj.name.startswith("box")]


def test_shape_keeps_the_mesh_on_the_card_for_its_refine(canvas, engine, fake_comfy):
    _, mesh = canvas
    mesh.refine = True
    bpy.context.window_manager.wf_create.profile = Profile.STANDARD.value
    serve_refined(fake_comfy, Profile.STANDARD, "ORGANIC")

    bpy.ops.wf_create.generate(node_name=mesh.name, step="SHAPE")
    finish_job()

    assert len(fake_comfy.prompts) == 1
    assert not created_meshes()
    assert mesh.shaped.glb.endswith("mesh_00001_.glb")
    assert mesh.shaped.source.endswith("coarse_00001_.glb")
    assert mesh.shaped.refiner == "hi3d"
    assert mesh.run_token == ""


def test_refine_finishes_the_mesh_the_card_shaped(canvas, engine, fake_comfy):
    _, mesh = canvas
    mesh.refine = True
    bpy.context.window_manager.wf_create.profile = Profile.STANDARD.value
    serve_refined(fake_comfy, Profile.STANDARD, "ORGANIC")
    bpy.ops.wf_create.generate(node_name=mesh.name, step="SHAPE")
    finish_job()

    bpy.ops.wf_create.generate(node_name=mesh.name, step="REFINE", free_first=False)
    finish_job()

    [generated] = created_meshes()
    assert "Hi3DRefineMesh" in {
        node["class_type"] for node in fake_comfy.prompts[1]["prompt"].values()
    }
    assert fake_comfy.frees == []
    assert generated["wf_refiner"] == "hi3d"
    assert mesh.last_mesh == generated
    assert mesh.shaped.glb == ""


def test_refine_without_a_shaped_mesh_starts_nothing(canvas, engine):
    _, mesh = canvas
    mesh.refine = True

    with pytest.raises(RuntimeError, match="Shape the mesh"):
        bpy.ops.wf_create.generate(node_name=mesh.name, step="REFINE")

    assert not state.job_running()


def test_a_card_that_does_not_refine_shapes_and_imports_at_once(canvas, engine, fake_comfy):
    serve_result(fake_comfy)
    _, mesh = canvas

    bpy.ops.wf_create.generate(node_name=mesh.name, step="SHAPE")
    finish_job()

    assert mesh.last_mesh is not None
