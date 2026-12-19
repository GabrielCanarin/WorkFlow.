import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.sides import View, ordered
from wf_create.core.views import (
    ANGLES_LORA,
    ViewsRequest,
    turn_prompt,
    views_graph,
)

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())


def request(**changes) -> ViewsRequest:
    values = {
        "reference": View.FRONT,
        "targets": (View.BACK,),
        "seed": 5,
        "prefix": "wf_create/run_1/",
    }
    return ViewsRequest(**(values | changes))


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


@pytest.mark.parametrize(
    ("reference", "target", "words"),
    [
        (View.FRONT, View.BACK, "back view"),
        (View.FRONT, View.RIGHT, "right side view"),
        (View.FRONT, View.LEFT, "left side view"),
        (View.BACK, View.FRONT, "back view"),
        (View.RIGHT, View.FRONT, "left side view"),
        (View.LEFT, View.BACK, "left side view"),
        (View.RIGHT, View.BACK, "right side view"),
    ],
)
def test_turn_prompt_turns_the_camera_from_the_users_image(reference, target, words):
    prompt = turn_prompt(reference, target)

    assert prompt == f"<sks> {words} eye-level shot medium shot"


def test_turn_prompt_rejects_the_reference_itself():
    with pytest.raises(ValueError, match="image itself"):
        turn_prompt(View.BACK, View.BACK)


def test_ordered_follows_the_walk_around_the_object():
    assert ordered([View.LEFT, View.FRONT, View.BACK]) == (View.FRONT, View.BACK, View.LEFT)


def test_the_viewers_right_is_the_objects_left_for_pixal3d():
    assert [view.pixal_input for view in View] == ["front", "left", "back", "right"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"targets": ()}, "at least one view"),
        ({"targets": (View.FRONT,)}, "your image already"),
        ({"targets": (View.BACK, View.BACK)}, "once per run"),
    ],
)
def test_views_request_rejects_bad_targets(changes, message):
    with pytest.raises(ValueError, match=message):
        request(**changes)


def test_graph_passes_the_engine_check():
    graph = views_graph(request(targets=(View.RIGHT, View.BACK, View.LEFT)))

    assert check_graph(graph.nodes, OBJECT_INFO) == []


def test_graph_saves_one_image_per_target_with_its_name():
    graph = views_graph(request(targets=(View.BACK, View.LEFT)))

    assert set(graph.saves) == {View.BACK, View.LEFT}
    prefixes = [graph.nodes[node]["inputs"]["filename_prefix"] for node in graph.saves.values()]
    assert prefixes == ["wf_create/run_1/view_back", "wf_create/run_1/view_left"]


def test_graph_loads_the_editor_once_for_every_view():
    graph = views_graph(request(targets=(View.RIGHT, View.BACK, View.LEFT)))

    assert len(nodes_of(graph.nodes, "UNETLoader")) == 1
    assert len(nodes_of(graph.nodes, "KSampler")) == 3
    assert len(nodes_of(graph.nodes, "LoadImage")) == 1


def test_graph_uses_the_angles_lora():
    graph = views_graph(request())

    loras = [node["inputs"]["lora_name"] for node in nodes_of(graph.nodes, "LoraLoaderModelOnly")]
    assert ANGLES_LORA in loras


def test_graph_prompts_turn_from_the_reference():
    graph = views_graph(request(reference=View.BACK, targets=(View.FRONT,)))

    prompts = [
        node["inputs"]["prompt"] for node in nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
    ]
    assert turn_prompt(View.BACK, View.FRONT) in prompts


def test_weights_sum_to_one():
    graph = views_graph(request(targets=(View.RIGHT, View.BACK)))

    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)
    assert set(graph.weights) <= set(graph.nodes)


def upstream_of(nodes: dict[str, dict], node: str, class_type: str) -> bool:
    # Whether a node of the type feeds the node, however far back.
    seen, todo = set(), [node]
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        seen.add(current)
        if current != node and nodes[current]["class_type"] == class_type:
            return True
        todo += [value[0] for value in nodes[current]["inputs"].values() if isinstance(value, list)]
    return False


def test_graph_turns_the_image_cut_out_on_white():
    graph = views_graph(request())

    [latent] = nodes_of(graph.nodes, "VAEEncode")
    crop = graph.nodes[latent["inputs"]["pixels"][0]]
    while crop["class_type"] != "ImageCropToMask":
        crop = graph.nodes[crop["inputs"]["image"][0]]
    assert crop["inputs"]["background"] == "#ffffff"


def test_graph_saves_each_view_cut_out_on_white():
    graph = views_graph(request(targets=(View.BACK, View.LEFT)))

    for save in graph.saves.values():
        framed = graph.nodes[graph.nodes[save]["inputs"]["images"][0]]
        assert framed["class_type"] == "ImageCropToMask"
        assert framed["inputs"]["background"] == "#ffffff"
        assert upstream_of(graph.nodes, save, "KSampler")


def test_graph_loads_the_background_remover_once():
    graph = views_graph(request(targets=(View.RIGHT, View.BACK, View.LEFT)))

    assert len(nodes_of(graph.nodes, "LoadBackgroundRemovalModel")) == 1
