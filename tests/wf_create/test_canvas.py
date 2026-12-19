from pathlib import Path

import bpy
import bpy.utils.previews
import pytest
from bpy.utils.previews import ImagePreviewCollection

import wf_create
from wf_create.canvas import cards
from wf_create.canvas.tree import CANVAS_NAME, ensure_canvas
from wf_create.runtime.jobs import JobState

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas_file(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.data


@pytest.fixture
def make_image(tmp_path):
    def make(name: str, width: int, height: int) -> Path:
        image = bpy.data.images.new(name, width, height)
        path = tmp_path / f"{name}.png"
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        return path

    return make


def cards_of(tree: bpy.types.NodeTree) -> tuple[bpy.types.Node, bpy.types.Node]:
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    mesh = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    return image, mesh


def texture_of(tree: bpy.types.NodeTree) -> bpy.types.Node:
    return next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeTexture")


def test_ensure_canvas_creates_image_wired_to_mesh_wired_to_texture(canvas_file):
    tree = ensure_canvas(canvas_file)

    assert tree.bl_idname == "WF_CreateTree"
    assert tree.name == CANVAS_NAME
    image, mesh = cards_of(tree)
    texture = texture_of(tree)
    assert len(tree.nodes) == 3
    assert {(link.from_node, link.to_node) for link in tree.links} == {
        (image, mesh),
        (mesh, texture),
    }
    assert image.remove_background
    assert mesh.target_height == pytest.approx(1.0)
    assert mesh.final_faces == 30_000


def test_ensure_canvas_keeps_an_existing_tree(canvas_file):
    tree = ensure_canvas(canvas_file)
    image, mesh = cards_of(tree)
    image.remove_background = False
    tree.nodes.remove(texture_of(tree))
    tree.nodes.remove(mesh)

    again = ensure_canvas(canvas_file)

    assert again == tree
    assert (
        len([group for group in canvas_file.node_groups if group.bl_idname == "WF_CreateTree"]) == 1
    )
    assert len(again.nodes) == 1
    assert not again.nodes[0].remove_background


def test_ensure_canvas_adds_a_texture_card_to_an_older_canvas_once(canvas_file):
    tree = ensure_canvas(canvas_file)
    _, mesh = cards_of(tree)
    tree.nodes.remove(texture_of(tree))
    del tree["wf_texture_card_added"]
    mesh.location = (100.0, 50.0)

    ensure_canvas(canvas_file)
    ensure_canvas(canvas_file)

    texture = texture_of(tree)
    assert len(tree.nodes) == 3
    assert [link.from_node for link in texture.inputs[0].links] == [mesh]
    assert tuple(texture.location) == pytest.approx((440.0, 50.0))


def test_a_texture_card_the_user_deleted_stays_deleted(canvas_file):
    tree = ensure_canvas(canvas_file)
    tree.nodes.remove(texture_of(tree))

    ensure_canvas(canvas_file)

    assert len(tree.nodes) == 2


def test_texture_card_defaults_make_every_map_at_2k(canvas_file):
    texture = texture_of(ensure_canvas(canvas_file))

    assert texture.size == "2048"
    assert (texture.map_color, texture.map_metal, texture.map_roughness, texture.map_ao) == (
        True,
        True,
        True,
        True,
    )


def test_canvas_survives_save_and_reload(canvas_file, tmp_path, make_image):
    path = make_image("shark", 64, 128)
    tree = ensure_canvas(canvas_file)
    image, mesh = cards_of(tree)
    image.image_path = str(path)
    image.remove_background = False
    mesh.target_height = 2.5
    mesh.final_faces = 12_000
    texture = texture_of(tree)
    texture.size = "4096"
    texture.map_metal = False
    blend = tmp_path / "canvas.blend"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False)
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend))

    assert bpy.types.NodeTree.bl_rna_get_subclass_py("WF_CreateTree") is not None
    assert bpy.types.Node.bl_rna_get_subclass_py("WF_CreateNodeMesh") is not None
    tree = bpy.data.node_groups[CANVAS_NAME]
    image, mesh = cards_of(tree)
    assert len(tree.links) == 2
    assert texture_of(tree).size == "4096"
    assert not texture_of(tree).map_metal
    assert Path(image.image_path) == path
    assert not image.remove_background
    assert mesh.target_height == pytest.approx(2.5)
    assert mesh.final_faces == 12_000


def test_image_source_reads_the_loaded_file(canvas_file, make_image):
    path = make_image("car", 64, 64)
    image, _ = cards_of(ensure_canvas(canvas_file))
    image.image_path = str(path)

    assert cards.image_source(image) == path


def test_image_source_rejects_a_card_without_an_image(canvas_file):
    image, _ = cards_of(ensure_canvas(canvas_file))

    with pytest.raises(ValueError, match="Load an image file"):
        cards.image_source(image)


def test_load_image_sets_the_file_on_the_card(canvas_file, make_image):
    path = make_image("lantern", 64, 64)
    tree = ensure_canvas(canvas_file)
    image, _ = cards_of(tree)

    result = bpy.ops.wf_create.load_image(
        filepath=str(path), tree_name=tree.name, node_name=image.name
    )

    assert result == {"FINISHED"}
    assert Path(image.image_path) == path


def test_load_image_rejects_an_unsupported_file(canvas_file, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("x", encoding="utf-8")
    tree = ensure_canvas(canvas_file)
    image, _ = cards_of(tree)

    with pytest.raises(RuntimeError, match="Unsupported image type"):
        bpy.ops.wf_create.load_image(filepath=str(text), tree_name=tree.name, node_name=image.name)

    assert image.image_path == ""


def test_preview_collection_is_freed_on_unregister(registered, make_image, monkeypatch):
    path = str(make_image("witch", 32, 32))
    freed: list[list[str]] = []
    remove = bpy.utils.previews.remove

    def spy(collection: ImagePreviewCollection) -> None:
        freed.append(list(collection))
        remove(collection)

    monkeypatch.setattr(bpy.utils.previews, "remove", spy)
    cards.thumbnail(path)

    wf_create.unregister()
    try:
        after = cards.thumbnail(path)
    finally:
        wf_create.register()

    assert freed == [[path]]
    assert after == 0


class LayoutDouble:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.enabled = True
        self.scale_y = 1.0

    def row(self, align: bool = False) -> "LayoutDouble":
        return self

    def column(self, align: bool = False) -> "LayoutDouble":
        return self

    def box(self) -> "LayoutDouble":
        return self

    def grid_flow(self, **options: object) -> "LayoutDouble":
        return self

    def prop(self, data: object, name: str, **options: object) -> None:
        self.calls.append(("prop", name))

    def operator(self, idname: str, **options: object) -> None:
        self.calls.append(("operator", idname))

    def label(self, text: str = "", icon: str = "NONE") -> None:
        self.calls.append(("label", text))

    def progress(self, **options: object) -> None:
        self.calls.append(("progress", options.get("text")))

    def template_icon(self, icon_value: int, scale: float = 1.0) -> None:
        self.calls.append(("icon", icon_value))


def test_mesh_card_draws_generate_without_an_engine_job(canvas_file, monkeypatch):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    mesh.error = "Out of video memory. Close other GPU apps and try again."
    monkeypatch.setattr(cards.state, "job", None)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    assert ("operator", "wf_create.generate") in layout.calls
    labels = [text for kind, text in layout.calls if kind == "label"]
    assert " ".join(labels[-2:]) == mesh.error


def draw_mesh_card(canvas_file, monkeypatch, **values) -> list[tuple[str, object]]:
    _, mesh = cards_of(ensure_canvas(canvas_file))
    for name, value in values.items():
        setattr(mesh, name, value)
    monkeypatch.setattr(cards.state, "job", None)
    layout = LayoutDouble()
    mesh.draw_buttons(bpy.context, layout)
    return layout.calls


def test_mesh_card_refines_by_default_and_hides_the_final_faces(canvas_file, monkeypatch):
    calls = draw_mesh_card(canvas_file, monkeypatch)

    props = [name for kind, name in calls if kind == "prop"]
    assert props[:2] == ["refine", "target_height"]
    assert "final_faces" not in props


def test_mesh_card_without_refine_draws_the_final_faces_over_the_height(canvas_file, monkeypatch):
    calls = draw_mesh_card(canvas_file, monkeypatch, refine=False)

    props = [name for kind, name in calls if kind == "prop"]
    assert props[:3] == ["refine", "final_faces", "target_height"]


def test_mesh_card_offers_to_select_its_last_mesh_without_any_text(canvas_file, monkeypatch):
    mesh = bpy.data.objects.new("Refined", bpy.data.meshes.new("Refined"))
    bpy.context.scene.collection.objects.link(mesh)
    mesh["wf_refiner"] = "hi3d"
    calls = draw_mesh_card(canvas_file, monkeypatch, last_mesh=mesh)

    assert ("operator", "wf_create.select_mesh") in calls
    assert not [call for call in calls if call[0] == "label"]


def test_mesh_card_hides_a_mesh_removed_from_the_scene(canvas_file, monkeypatch):
    mesh = bpy.data.objects.new("Gone", bpy.data.meshes.new("Gone"))
    mesh["wf_refiner"] = "hi3d"
    calls = draw_mesh_card(canvas_file, monkeypatch, last_mesh=mesh)

    assert ("operator", "wf_create.select_mesh") not in calls


class RunningJob:
    def __init__(self, tag: str | None) -> None:
        self.tag = tag

    def snapshot(self) -> JobState:
        return JobState(running=True, progress=0.4, message="Shaping", tag=self.tag)


@pytest.fixture
def running_job(canvas_file):
    # Restored before the stage unregisters, which aborts the real job.
    real = cards.state.job

    def run(tag: str | None) -> None:
        cards.state.job = RunningJob(tag)

    yield run
    cards.state.job = real


def test_mesh_card_draws_progress_and_cancel_for_its_own_generation(canvas_file, running_job):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    mesh.run_token = "a" * 32
    running_job("a" * 32)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    assert ("progress", "Shaping") in layout.calls
    assert ("operator", "wf_create.cancel_generation") in layout.calls
    assert ("operator", "wf_create.generate") not in layout.calls


@pytest.mark.parametrize("tag", [None, "b" * 32])
def test_mesh_card_disables_generate_while_another_job_runs(canvas_file, running_job, tag):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    mesh.run_token = "a" * 32
    running_job(tag)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    assert ("operator", "wf_create.generate") in layout.calls
    assert not layout.enabled
    assert not [call for call in layout.calls if call[0] == "progress"]


def test_image_card_loads_the_thumbnail_of_its_file(canvas_file, make_image, monkeypatch):
    path = make_image("shark", 32, 32)
    image, _ = cards_of(ensure_canvas(canvas_file))
    image.image_path = str(path)
    loaded: list[str] = []
    load = ImagePreviewCollection.load

    def spy(collection: ImagePreviewCollection, name: str, *arguments: object) -> object:
        loaded.append(name)
        return load(collection, name, *arguments)

    monkeypatch.setattr(ImagePreviewCollection, "load", spy)
    layout = LayoutDouble()

    image.draw_buttons(bpy.context, layout)

    assert loaded == [str(path)]
    assert not [call for call in layout.calls if call[0] == "label"]
    assert ("operator", "wf_create.load_image") in layout.calls
    assert ("operator", "wf_create.paste_image") in layout.calls


def draw_views_card(canvas_file, monkeypatch, wired: bool = True) -> list[tuple[str, object]]:
    tree = ensure_canvas(canvas_file)
    image, _ = cards_of(tree)
    views = tree.nodes.new(cards.WF_CreateNodeViews.bl_idname)
    if wired:
        tree.links.new(image.outputs[0], views.inputs[0])
    monkeypatch.setattr(cards.state, "job", None)
    layout = LayoutDouble()
    views.draw_buttons(bpy.context, layout)
    return layout.calls


def test_views_card_draws_the_users_side_and_the_three_others(canvas_file, monkeypatch):
    calls = draw_views_card(canvas_file, monkeypatch)

    props = [name for kind, name in calls if kind == "prop"]
    labels = [text for kind, text in calls if kind == "label"]
    assert props == ["reference", "use", "use", "use"]
    assert labels[0] == "Front"
    assert ("operator", "wf_create.generate_views") in calls
    assert ("operator", "wf_create.load_view") not in calls
    icons = [value for kind, value in calls if kind == "icon"]
    assert len(icons) == 4


def test_views_card_without_an_image_writes_no_hint(canvas_file, monkeypatch):
    calls = draw_views_card(canvas_file, monkeypatch, wired=False)

    labels = [text for kind, text in calls if kind == "label"]
    assert "Connect an Image card" not in labels
    assert ("operator", "wf_create.generate_views") in calls


def test_texture_card_draws_size_maps_and_its_own_generate(canvas_file, monkeypatch):
    texture = texture_of(ensure_canvas(canvas_file))
    monkeypatch.setattr(cards.state, "job", None)
    layout = LayoutDouble()

    texture.draw_buttons(bpy.context, layout)

    props = [name for kind, name in layout.calls if kind == "prop"]
    assert props == ["size", "map_color", "map_metal", "map_roughness", "map_ao"]
    assert ("operator", "wf_create.generate_texture") in layout.calls
    assert ("operator", "wf_create.generate") not in layout.calls


def test_texture_card_draws_progress_and_cancel_for_its_own_run(canvas_file, running_job):
    texture = texture_of(ensure_canvas(canvas_file))
    texture.run_token = "c" * 32
    running_job("c" * 32)
    layout = LayoutDouble()

    texture.draw_buttons(bpy.context, layout)

    assert ("operator", "wf_create.cancel_generation") in layout.calls
