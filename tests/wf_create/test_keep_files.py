from pathlib import Path

import bpy
import pytest
from blend_builders import save_image

from wf_create.canvas.cards import image_source
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.sides import View
from wf_create.services.keep_files import (
    keep_references,
    leftover_textures,
    prune_missing,
)
from wf_create.services.part_cards import add_flow, set_images

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    return tree, image


@pytest.fixture
def temporary(tmp_path) -> Path:
    folder = tmp_path / "engine" / "output"
    folder.mkdir(parents=True)
    return folder


def part_with(tree, images: list[Path], name: str = "Dress") -> bpy.types.Node:
    part = tree.nodes.new("WF_CreateNodePart")
    part.part = name
    set_images(part, images)
    return part


def test_the_chosen_image_of_a_part_is_kept_beside_the_blend(canvas, temporary, tmp_path):
    tree, _ = canvas
    made = [save_image(temporary / f"v{n}.png", 4, 4) for n in range(2)]
    part = part_with(tree, made)
    part.chosen = 1
    blend = tmp_path / "project" / "witch.blend"

    keep_references(tree, blend, [temporary])

    kept = blend.parent / "references" / "Dress.png"
    assert kept.is_file()
    assert part.images[1].path == "//references/Dress.png"
    assert part.images[0].path == str(made[0])


def test_a_pasted_image_is_kept_but_a_loaded_one_stays_where_it_is(canvas, temporary, tmp_path):
    tree, image = canvas
    loaded_card = tree.nodes.new("WF_CreateNodeImage")
    loaded = save_image(tmp_path / "mine" / "dog.png", 4, 4)
    loaded_card.image_path = str(loaded)
    image.image_path = str(save_image(temporary / "pasted_1.png", 4, 4))
    blend = tmp_path / "project" / "dog.blend"

    keep_references(tree, blend, [temporary])

    assert image.image_path == "//references/pasted_1.png"
    assert loaded_card.image_path == str(loaded)


def test_views_made_from_a_kept_image_stay_up_to_date(canvas, temporary, tmp_path):
    tree, _ = canvas
    part = part_with(tree, [save_image(temporary / "v0.png", 4, 4)])
    views = add_flow(tree, part)[0]
    views.slot(View.BACK).use = True
    views.slot(View.BACK).path = str(save_image(temporary / "back.png", 4, 4))
    views.slot(View.BACK).made_from = views.stamp()
    blend = tmp_path / "project" / "witch.blend"

    keep_references(tree, blend, [temporary])
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))

    assert views.ready_views() == [(View.BACK, views.slot(View.BACK).path)]
    assert image_source(part) == blend.parent / "references" / "Dress.png"


def test_saving_as_elsewhere_takes_the_kept_images_along(canvas, temporary, tmp_path):
    tree, _ = canvas
    part = part_with(tree, [save_image(temporary / "v0.png", 4, 4)])
    first = tmp_path / "one" / "witch.blend"
    keep_references(tree, first, [temporary])
    bpy.ops.wm.save_as_mainfile(filepath=str(first))
    second = tmp_path / "two" / "witch.blend"

    keep_references(tree, second, [temporary])

    assert (second.parent / "references" / "Dress.png").is_file()
    assert part.images[0].path == "//references/Dress.png"


def test_variations_whose_files_are_gone_leave_the_part_card(canvas, temporary):
    tree, _ = canvas
    made = [save_image(temporary / f"v{n}.png", 4, 4) for n in range(3)]
    part = part_with(tree, made)
    part.chosen = 2
    made[0].unlink()

    prune_missing(tree)

    assert [item.path for item in part.images] == [str(made[1]), str(made[2])]
    assert part.chosen_path() == str(made[2])


def textured(name: str, folder: Path) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    bpy.context.scene.collection.objects.link(obj)
    material = bpy.data.materials.new(f"M_{name}")
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(save_image(folder / f"T_{name}_BaseColor.png", 4, 4)))
    obj.data.materials.append(material)
    return obj


def test_textures_of_meshes_no_longer_in_a_scene_are_left_over(canvas, tmp_path):
    textures = tmp_path / "project" / "textures"
    kept = textured("Dog", textures / "Dog")
    gone = textured("Cat", textures / "Cat")
    kept.name = "Renamed Dog"
    bpy.data.objects.remove(gone)
    (textures / "Mine").mkdir()
    (textures / "Mine" / "wood.png").write_bytes(b"x")

    assert leftover_textures(tmp_path / "project" / "x.blend") == [textures / "Cat"]
