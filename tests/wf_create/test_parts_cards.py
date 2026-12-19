import functools
from pathlib import Path

import bpy
import pytest
from blend_builders import save_image
from engine_doubles import FakeSession, install_fake_engine
from fake_comfy import PROMPT_ID, event

from wf_create import completion, state
from wf_create.canvas.cards import image_source, part_blocked, removes_background, wired_image
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.part_prompts import Kind, Subject
from wf_create.core.parts_graph import MAX_VARIATIONS, suggest_graph
from wf_create.operators import edit_parts
from wf_create.operators.suggest_parts import fill_rows

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    image.image_path = str(save_image(tmp_path / "witch.png", 8, 8))
    parts = tree.nodes.new("WF_CreateNodeParts")
    tree.links.new(image.outputs[0], parts.inputs[0])
    return tree, parts


@pytest.fixture
def engine(registered, monkeypatch, fake_comfy):
    install_fake_engine(registered)
    session = FakeSession(port=fake_comfy.port)
    monkeypatch.setattr(state, "session", session)
    fake_comfy.output_root = state.engine_paths().output
    fake_comfy.output_root.mkdir(parents=True, exist_ok=True)
    fake_comfy.parts_requests = []
    monkeypatch.setattr(state, "run_parts", functools.partial(_run_parts, fake_comfy))
    return session


def names(parts: bpy.types.Node) -> list[str]:
    return [item.name for item in parts.items]


def serve_parts(fake_comfy, counts: list[int], tag: str = "a") -> list[list[Path]]:
    # The parts loop has its own tests; here the run hands back files, as the engine would.
    folder = fake_comfy.output_root / "wf_create" / tag
    made = [
        [save_image(folder / f"part_{index}_{n}.png", 4, 4) for n in range(count)]
        for index, count in enumerate(counts)
    ]
    fake_comfy.parts_made = made
    return made


def _run_parts(fake_comfy, client, request, *args):
    fake_comfy.parts_requests.append(request)
    report = args[3]
    report(1.0, "Done")
    return fake_comfy.parts_made


def finish_job() -> None:
    state.job.join(10)
    completion.poll()


def part_cards(tree: bpy.types.NodeTree) -> list[bpy.types.Node]:
    return [node for node in tree.nodes if node.bl_idname == "WF_CreateNodePart"]


def test_add_part_adds_empty_rows(canvas):
    _, parts = canvas

    bpy.ops.wf_create.add_part(node_name=parts.name)
    bpy.ops.wf_create.add_part(node_name=parts.name)

    assert names(parts) == ["", ""]


def test_remove_part_drops_the_row(canvas):
    _, parts = canvas
    for name in ("hat", "dress", "staff"):
        parts.add_part(name)

    bpy.ops.wf_create.remove_part(node_name=parts.name, index=0)

    assert names(parts) == ["dress", "staff"]


def test_remove_part_refuses_a_missing_row(canvas):
    _, parts = canvas

    with pytest.raises(RuntimeError, match="no row 3"):
        bpy.ops.wf_create.remove_part(node_name=parts.name, index=2)


def test_generate_parts_creates_one_wired_part_card_per_ticked_row(canvas, engine, fake_comfy):
    tree, parts = canvas
    for name in ("hat", "dress", "boots"):
        parts.add_part(name)
    parts.items[1].use = False
    made = serve_parts(fake_comfy, [2, 2])

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()

    cards = part_cards(tree)
    assert [card.part for card in cards] == ["hat", "boots"]
    assert [[item.path for item in card.images] for card in cards] == [
        [str(path) for path in files] for files in made
    ]
    assert all(card.inputs[0].links[0].from_node == parts for card in cards)
    assert [parts.items[row].card for row in (0, 2)] == [card.uid for card in cards]
    assert cards[0].location.y == pytest.approx(parts.location.y)
    assert cards[1].location.y < cards[0].location.y
    assert cards[0].location.y - cards[1].location.y < 700
    assert parts.items[1].card == ""
    assert parts.run_token == ""


def flow_after(card: bpy.types.Node) -> list[str]:
    # The card types wired one after another from this card's output.
    chain = []
    while card.outputs and card.outputs[0].links:
        card = card.outputs[0].links[0].to_node
        chain.append(card.bl_idname)
    return chain


def test_generate_parts_wires_each_new_part_into_views_3d_and_texture(canvas, engine, fake_comfy):
    tree, parts = canvas
    for name in ("hat", "boots"):
        parts.add_part(name)
    serve_parts(fake_comfy, [1, 1])

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()

    for card in part_cards(tree):
        assert flow_after(card) == [
            "WF_CreateNodeViews",
            "WF_CreateNodeMesh",
            "WF_CreateNodeTexture",
        ]
        views = card.outputs[0].links[0].to_node
        assert views.location.y == pytest.approx(card.location.y)
        assert views.location.x > card.location.x
        assert views.wanted() == []


def test_generating_a_part_again_keeps_its_flow(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    serve_parts(fake_comfy, [1], "first")
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    count = len(tree.nodes)
    serve_parts(fake_comfy, [1], "second")

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()

    assert len(tree.nodes) == count


def test_generate_parts_sends_the_ticked_rows_and_every_named_row(canvas, engine, fake_comfy):
    _, parts = canvas
    for name in ("staff", "hat", " "):
        parts.add_part(name)
    parts.items[1].use = False
    serve_parts(fake_comfy, [1])

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()

    (request,) = fake_comfy.parts_requests
    assert request.parts == ("staff",)
    assert request.known == ("staff", "hat")


def test_generate_parts_describes_the_subject_suggest_parts_found(canvas, engine, fake_comfy):
    _, parts = canvas
    parts.add_part("Saddle")
    parts.subject, parts.subject_kind = "wolf", "CREATURE"
    serve_parts(fake_comfy, [1])

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()

    (request,) = fake_comfy.parts_requests
    assert request.subject == Subject("wolf", Kind.CREATURE)


def test_generate_parts_again_refreshes_the_same_card(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    serve_parts(fake_comfy, [2], "first")
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    card = part_cards(tree)[0]
    card.chosen = 1
    made = serve_parts(fake_comfy, [2], "second")

    bpy.ops.wf_create.generate_parts(node_name=parts.name, index=0)
    finish_job()

    assert part_cards(tree) == [card]
    assert [item.path for item in card.images] == [str(path) for path in made[0]]
    assert card.chosen == 0


def test_generate_parts_refuses_without_rows(canvas, engine):
    _, parts = canvas

    with pytest.raises(RuntimeError, match="at least one part"):
        bpy.ops.wf_create.generate_parts(node_name=parts.name)

    assert not state.job_running()


def test_redo_part_replaces_only_that_variation(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    first = serve_parts(fake_comfy, [2], "first")
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    card = part_cards(tree)[0]
    again = serve_parts(fake_comfy, [1], "again")

    bpy.ops.wf_create.redo_part(node_name=card.name, index=1)
    finish_job()

    assert [item.path for item in card.images] == [str(first[0][0]), str(again[0][0])]
    assert fake_comfy.parts_requests[-1].variations == 1


def test_redo_part_past_the_last_variation_adds_one_and_chooses_it(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    first = serve_parts(fake_comfy, [2], "first")
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    card = part_cards(tree)[0]
    added = serve_parts(fake_comfy, [1], "added")

    bpy.ops.wf_create.redo_part(node_name=card.name, index=2)
    finish_job()

    assert [item.path for item in card.images] == [*map(str, first[0]), str(added[0][0])]
    assert card.chosen == 2
    assert fake_comfy.parts_requests[-1].variations == 1


def test_redo_part_refuses_more_than_the_variation_limit(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    serve_parts(fake_comfy, [MAX_VARIATIONS])
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    card = part_cards(tree)[0]

    with pytest.raises(RuntimeError, match=f"up to {MAX_VARIATIONS} variations"):
        bpy.ops.wf_create.redo_part(node_name=card.name, index=MAX_VARIATIONS)

    assert not state.job_running()


def test_open_part_image_opens_that_variation_file(canvas, engine, fake_comfy, monkeypatch):
    tree, parts = canvas
    parts.add_part("hat")
    made = serve_parts(fake_comfy, [2])
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    card = part_cards(tree)[0]
    opened: list[str] = []
    monkeypatch.setattr(edit_parts, "open_file", opened.append)

    bpy.ops.wf_create.open_part_image(node_name=card.name, index=1)

    assert opened == [str(made[0][1])]


def test_redo_part_refuses_a_card_without_its_parts_card(canvas, engine):
    tree, _ = canvas
    card = tree.nodes.new("WF_CreateNodePart")

    with pytest.raises(RuntimeError, match="Parts card"):
        bpy.ops.wf_create.redo_part(node_name=card.name)


def test_suggest_parts_fills_the_rows(canvas, engine, fake_comfy):
    _, parts = canvas
    graph = suggest_graph()
    fake_comfy.script = [event("executing", node=None, prompt_id=PROMPT_ID)]
    fake_comfy.history_entry = {
        "outputs": {graph.text_node: {"text": ["young witch | PERSON\nHat\nCloak"]}},
        "status": {"status_str": "success", "completed": True, "messages": []},
    }

    bpy.ops.wf_create.suggest_parts(node_name=parts.name)
    finish_job()

    assert names(parts) == ["Body", "Head", "Hair", "Hat", "Cloak"]
    assert (parts.subject, parts.subject_kind) == ("young witch", "PERSON")
    assert parts.error == ""


def test_fill_rows_replaces_only_untouched_suggestions(canvas):
    _, parts = canvas
    fill_rows(parts, ["Cloak", "Staff", "Hat", "Belt"])
    parts.items[2].card = "some-card"
    parts.items[3].name = "Belt Buckle"
    parts.add_part("typed")

    fill_rows(parts, ["Hat", "Boots"])

    assert names(parts) == ["Hat", "Belt Buckle", "typed", "Boots"]
    assert [item.suggested for item in parts.items] == [True, False, False, True]


def test_generate_parts_puts_images_on_the_row_with_that_name(canvas, engine, fake_comfy):
    tree, parts = canvas
    for name in ("hat", "dress", "shoes"):
        parts.add_part(name)
    parts.items[0].use = False
    serve_parts(fake_comfy, [1, 1])

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    parts.items.remove(0)
    finish_job()

    assert [card.part for card in part_cards(tree)] == ["dress", "shoes"]
    assert [bool(item.card) for item in parts.items] == [True, True]


def test_a_renamed_part_card_still_belongs_to_its_row(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    serve_parts(fake_comfy, [1], "first")
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    card = part_cards(tree)[0]
    card.name = "My Hat"
    serve_parts(fake_comfy, [1], "second")

    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()

    assert part_cards(tree) == [card]
    assert part_blocked(card) is None


def test_a_parts_card_wired_to_another_part_card_gets_its_own(canvas, engine, fake_comfy):
    tree, parts = canvas
    parts.add_part("hat")
    serve_parts(fake_comfy, [1], "first")
    bpy.ops.wf_create.generate_parts(node_name=parts.name)
    finish_job()
    other = tree.nodes.new("WF_CreateNodeParts")
    tree.links.new(parts.inputs[0].links[0].from_node.outputs[0], other.inputs[0])
    other.add_part("hat").card = parts.items[0].card
    serve_parts(fake_comfy, [1], "second")

    bpy.ops.wf_create.generate_parts(node_name=other.name)
    finish_job()

    first, second = part_cards(tree)
    assert first.inputs[0].links[0].from_node == parts
    assert second.inputs[0].links[0].from_node == other


def test_three_d_card_takes_the_chosen_part_image(canvas, tmp_path):
    tree, _ = canvas
    card = tree.nodes.new("WF_CreateNodePart")
    for name in ("one", "two"):
        card.images.add().path = str(tmp_path / f"{name}.png")
    card.chosen = 1
    mesh = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    tree.links.new(card.outputs[0], mesh.inputs[0])

    source = wired_image(mesh)

    assert source == card
    assert image_source(source) == tmp_path / "two.png"
    assert removes_background(source)


def test_image_source_of_an_empty_part_card_asks_to_generate_it(canvas):
    tree, _ = canvas
    card = tree.nodes.new("WF_CreateNodePart")
    card.part = "hat"

    with pytest.raises(ValueError, match="Generate the hat"):
        image_source(card)
