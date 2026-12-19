import bpy
import pytest
from blend_builders import export_glb, save_image
from engine_doubles import FakeSession, install_fake_engine
from fake_comfy import PROMPT_ID, event

from wf_create import completion, state
from wf_create.canvas.cards import WF_CreateNodeViews
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.graphs import MeshRequest, image_to_mesh
from wf_create.core.profiles import Profile
from wf_create.core.sides import View
from wf_create.core.views import ViewsRequest, views_graph

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    mesh = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    image.image_path = str(save_image(tmp_path / "dress.png", 10, 20, white_rows=range(5, 15)))
    mesh.refine = False
    views = tree.nodes.new(WF_CreateNodeViews.bl_idname)
    tree.links.new(image.outputs[0], views.inputs[0])
    tree.links.new(views.outputs[0], mesh.inputs[0])
    return image, views, mesh


@pytest.fixture
def engine(registered, monkeypatch, fake_comfy):
    install_fake_engine(registered)
    monkeypatch.setattr(state, "session", FakeSession(port=fake_comfy.port))
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)


def saved(name: str) -> dict:
    return {"filename": name, "subfolder": "wf_create/run", "type": "output"}


def serve(fake_comfy, outputs: dict) -> None:
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": outputs,
        "status": {"status_str": "success", "completed": True, "messages": []},
    }


def finish_job() -> None:
    state.job.join(10)
    completion.poll()


def serve_views(fake_comfy, targets: tuple[View, ...]) -> None:
    graph = views_graph(ViewsRequest(View.FRONT, targets, 1, "wf_create/run/"))
    folder = fake_comfy.output_root / "wf_create" / "run"
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for view, node in graph.saves.items():
        name = f"view_{view.value.lower()}_00001_.png"
        save_image(folder / name, 4, 4)
        outputs[node] = {"images": [saved(name)]}
    serve(fake_comfy, outputs)


def test_new_views_card_ticks_no_view(canvas):
    _, views, _ = canvas

    assert [item.side for item in views.views] == ["FRONT", "RIGHT", "BACK", "LEFT"]
    assert views.wanted() == []


def test_wanted_views_skip_the_users_own_side(canvas):
    _, views, _ = canvas
    views.slot(View.FRONT).use = True
    views.reference = "BACK"

    assert views.wanted() == [View.FRONT]


def test_generate_views_puts_each_image_on_its_side(canvas, engine, fake_comfy):
    _, views, _ = canvas
    views.slot(View.BACK).use = True
    views.slot(View.LEFT).use = True
    serve_views(fake_comfy, (View.BACK, View.LEFT))

    result = bpy.ops.wf_create.generate_views(tree_name=views.id_data.name, node_name=views.name)
    finish_job()

    assert result == {"FINISHED"}
    assert views.slot(View.BACK).path.endswith("view_back_00001_.png")
    assert views.slot(View.LEFT).path.endswith("view_left_00001_.png")
    assert views.slot(View.RIGHT).path == ""
    assert views.run_token == ""
    assert views.error == ""


def test_generate_one_view_ticks_it(canvas, engine, fake_comfy):
    _, views, _ = canvas
    serve_views(fake_comfy, (View.RIGHT,))

    bpy.ops.wf_create.generate_views(tree_name=views.id_data.name, node_name=views.name, index=1)
    finish_job()

    assert views.slot(View.RIGHT).use
    assert views.slot(View.RIGHT).path.endswith("view_right_00001_.png")


def test_generate_views_refuses_a_card_without_an_image(canvas, engine):
    _, views, _ = canvas
    views.id_data.links.remove(views.inputs[0].links[0])

    with pytest.raises(RuntimeError, match="Connect an Image card"):
        bpy.ops.wf_create.generate_views(tree_name=views.id_data.name, node_name=views.name)

    assert not state.job_running()
    assert views.run_token == ""


def test_generate_views_refuses_the_users_own_side(canvas, engine):
    _, views, _ = canvas

    with pytest.raises(RuntimeError, match="your image already"):
        bpy.ops.wf_create.generate_views(
            tree_name=views.id_data.name, node_name=views.name, index=0
        )

    assert not state.job_running()


def test_views_made_for_another_side_or_image_are_out_of_date(canvas, engine, fake_comfy, tmp_path):
    image, views, _ = canvas
    views.slot(View.BACK).use = True
    serve_views(fake_comfy, (View.BACK,))
    bpy.ops.wf_create.generate_views(tree_name=views.id_data.name, node_name=views.name)
    finish_job()
    fresh = views.ready_views()

    views.reference = "RIGHT"
    after_turn = views.ready_views()
    views.reference = "FRONT"
    image.image_path = str(save_image(tmp_path / "other.png", 10, 20))
    after_swap = views.ready_views()

    assert [view for view, _ in fresh] == [View.BACK]
    assert after_turn == []
    assert after_swap == []


def test_a_view_whose_file_was_deleted_is_not_sent(canvas, tmp_path):
    _, views, _ = canvas
    back = save_image(tmp_path / "back.png", 4, 4)
    views.slot(View.BACK).path = str(back)
    views.slot(View.BACK).made_from = views.stamp()
    back.unlink()

    assert views.ready_views() == []


def test_clear_view_drops_the_image_but_keeps_the_file(canvas, tmp_path):
    _, views, _ = canvas
    back = save_image(tmp_path / "back.png", 4, 4)
    views.slot(View.BACK).path = str(back)

    bpy.ops.wf_create.clear_view(tree_name=views.id_data.name, node_name=views.name, index=2)

    assert views.slot(View.BACK).path == ""
    assert back.is_file()


def test_3d_card_sends_the_ready_views_in_walking_order(canvas, engine, fake_comfy, tmp_path):
    _, views, mesh = canvas
    views.reference = "BACK"
    views.slot(View.FRONT).use = True
    views.slot(View.FRONT).path = str(save_image(tmp_path / "front.png", 4, 4))
    views.slot(View.FRONT).made_from = views.stamp()
    request = MeshRequest(True, 30_000, 1, "wf_create/run/", Profile.LIGHT)
    request = MeshRequest(**{**request.__dict__, "views": (View.FRONT, View.BACK)})
    graph = image_to_mesh(request)
    folder = fake_comfy.output_root / "wf_create" / "run"
    folder.mkdir(parents=True, exist_ok=True)
    export_glb(folder / "mesh_00001_.glb", [(0.0, 0.0, 1.0)])
    save_image(folder / "crop_00001_.png", 4, 4)
    serve(
        fake_comfy,
        {
            graph.mesh_node: {"3d": [saved("mesh_00001_.glb")]},
            graph.crop_node: {"images": [saved("crop_00001_.png")]},
        },
    )

    bpy.ops.wf_create.generate(tree_name=mesh.id_data.name, node_name=mesh.name)
    finish_job()

    prompt = fake_comfy.prompts[0]["prompt"]
    classes = {node["class_type"] for node in prompt.values()}
    assert "Pixal3DMultiViewConditioning" in classes
    assert [upload["filename"] for upload in fake_comfy.uploads] == ["front.png", "view1_dress.png"]
    assert mesh.last_mesh is not None


def test_3d_card_without_ready_views_uses_the_image_alone(canvas, engine, fake_comfy):
    _, _, mesh = canvas
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]

    bpy.ops.wf_create.generate(tree_name=mesh.id_data.name, node_name=mesh.name)
    state.job.join(10)

    prompt = fake_comfy.prompts[0]["prompt"]
    classes = {node["class_type"] for node in prompt.values()}
    assert "Pixal3DConditioning" in classes
    assert [upload["filename"] for upload in fake_comfy.uploads] == ["dress.png"]
    completion.poll()
