import json
from pathlib import Path

import pytest

from wf_create.core.graphs import check_graph
from wf_create.core.parts_graph import (
    CHECK_SIZE,
    PART_SIZE,
    EditSpec,
    PartsRequest,
    Question,
    ask_graph,
    edit_graph,
    finish_graph,
    frame_graph,
    part_slug,
    suggest_graph,
)

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def source(nodes: dict[str, dict], node: dict, field: str) -> dict:
    return nodes[node["inputs"][field][0]]


def test_frame_graph_cuts_the_subject_out_on_white():
    graph = frame_graph("run/drafts/")

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (crop,) = nodes_of(graph.nodes, "ImageCropToMask")
    assert crop["inputs"]["width"] == crop["inputs"]["height"] == PART_SIZE
    assert crop["inputs"]["background"] == "#ffffff"
    (save,) = graph.saves
    assert graph.nodes[save]["inputs"]["filename_prefix"] == "run/drafts/source"
    assert [len(loads) for loads in graph.loads] == [1]


def test_edit_graph_draws_a_close_up_from_the_region_enlarged_to_the_drawing_size():
    job = EditSpec(
        "Keep only the necklace.", 1, 3, "p", "Drawing", size=768, region=(400, 380, 210)
    )

    graph = edit_graph([job])

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (crop,) = nodes_of(graph.nodes, "ImageCrop")
    assert (crop["inputs"]["x"], crop["inputs"]["y"], crop["inputs"]["width"]) == (400, 380, 210)
    (scale,) = nodes_of(graph.nodes, "ImageScale")
    assert scale["inputs"]["width"] == scale["inputs"]["height"] == 768
    (text,) = nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
    assert source(graph.nodes, text, "image1") is scale


def test_edit_graph_draws_every_job_with_the_models_loaded_once():
    jobs = [
        EditSpec("Keep only the hat.", 3, 11, "run/drafts/edit_1", "Drawing the hat"),
        EditSpec("Bare body.", 1, 12, "run/drafts/edit_2", "Drawing the body", second=True),
    ]

    graph = edit_graph(jobs)

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    for class_type in ("UNETLoader", "CLIPLoader", "VAELoader"):
        assert len(nodes_of(graph.nodes, class_type)) == 1
    texts = nodes_of(graph.nodes, "TextEncodeQwenImageEditPlus")
    assert [t["inputs"]["prompt"] for t in texts] == ["Keep only the hat.", "Bare body."]
    assert ["image2" in t["inputs"] for t in texts] == [False, True]
    assert [len(loads) for loads in graph.loads] == [1, 2]
    latents = nodes_of(graph.nodes, "EmptySD3LatentImage")
    assert [latent["inputs"]["batch_size"] for latent in latents] == [3, 1]
    samplers = nodes_of(graph.nodes, "KSampler")
    assert [(s["inputs"]["seed"], s["inputs"]["steps"]) for s in samplers] == [(11, 4), (12, 4)]
    # Only image 1 is a latent reference, so the mannequin guides without being copied.
    encodes = nodes_of(graph.nodes, "VAEEncode")
    assert [e["inputs"]["pixels"] for e in encodes] == [[loads[0], 0] for loads in graph.loads]
    assert [graph.nodes[s]["inputs"]["filename_prefix"] for s in graph.saves] == [
        "run/drafts/edit_1",
        "run/drafts/edit_2",
    ]
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_ask_graph_answers_every_picture_in_one_run():
    questions = (
        Question("Whole?"),
        Question("Close-up?", region=(280, 0, 400, 400)),
        Question("Same colors?", paired=True),
        Question("List them.", tokens=90),
    )

    graph = ask_graph([(questions, True), ((Question("What?", tokens=24),), False)])

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert len(nodes_of(graph.nodes, "CLIPLoader")) == 1
    assert len(nodes_of(graph.nodes, "LoadBackgroundRemovalModel")) == 1
    first, second = (
        [source(graph.nodes, graph.nodes[node], "source") for node in answers]
        for answers in graph.answer_nodes
    )
    assert [g["inputs"]["prompt"] for g in first] == [q.text for q in questions]
    assert [g["inputs"]["max_length"] for g in first] == [8, 8, 8, 90]
    assert all(g["inputs"]["sampling_mode"] == "off" for g in first + second)
    framed = source(graph.nodes, first[0], "image")
    assert framed["class_type"] == "ImageCropToMask"
    assert framed["inputs"]["width"] == CHECK_SIZE
    crop = source(graph.nodes, first[1], "image")
    assert (crop["class_type"], crop["inputs"]["x"], crop["inputs"]["width"]) == (
        "ImageCrop",
        280,
        400,
    )
    stitch = source(graph.nodes, first[2], "image")
    assert stitch["class_type"] == "ImageStitch"
    assert source(graph.nodes, stitch, "image1")["inputs"]["image"] == [graph.reference_node, 0]
    assert second[0]["inputs"]["image"] == [graph.image_nodes[1], 0]


def test_ask_graph_without_framing_or_pairs_reads_the_image_as_is():
    graph = ask_graph([((Question("What is it?", tokens=24),), False)])

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert graph.reference_node is None
    assert nodes_of(graph.nodes, "RemoveBackground") == []


@pytest.mark.parametrize("asks", [[], [((), False)]])
def test_ask_graph_needs_a_question(asks):
    with pytest.raises(ValueError, match="at least one question"):
        ask_graph(asks)


def test_edit_graph_needs_a_drawing():
    with pytest.raises(ValueError, match="at least one picture"):
        edit_graph([])


def test_finish_graph_frames_each_drawing_under_its_part_name():
    graph = finish_graph([(2, "run/hat"), (1, "run/dress")])

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert len(graph.loads) == len(graph.saves) == 3
    assert len(nodes_of(graph.nodes, "LoadBackgroundRemovalModel")) == 1
    assert [graph.nodes[s]["inputs"]["filename_prefix"] for s in graph.saves] == [
        "run/hat",
        "run/hat",
        "run/dress",
    ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"parts": ()}, "at least one part"),
        ({"parts": ("  ",)}, "name"),
        ({"variations": 0}, "Variations"),
        ({"variations": 9}, "Variations"),
    ],
)
def test_parts_request_rejects_bad_values(changes, message):
    values = {"parts": ("hat",), "variations": 2, "seed": 1, "prefix": "p/"}

    with pytest.raises(ValueError, match=message):
        PartsRequest(**(values | changes))


def test_suggest_graph_asks_the_vision_model_without_sampling():
    graph = suggest_graph()

    assert check_graph(graph.nodes, OBJECT_INFO) == []
    (generate,) = nodes_of(graph.nodes, "TextGenerate")
    assert generate["inputs"]["sampling_mode"] == "off"
    assert graph.nodes[graph.text_node]["class_type"] == "PreviewAny"


@pytest.mark.parametrize(
    ("name", "slug"), [("Lantern Glass", "lantern_glass"), (" Hat! ", "hat"), ("??", "part")]
)
def test_part_slug_is_a_safe_file_name(name, slug):
    assert part_slug(name) == slug
