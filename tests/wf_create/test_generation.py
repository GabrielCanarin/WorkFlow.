import time
from dataclasses import replace

import pytest
from fake_comfy import PROMPT_ID, event, output

from wf_create.core.graphs import Graph
from wf_create.core.refine import RefineGraph, Refiner
from wf_create.runtime.comfy import ComfyClient
from wf_create.runtime.generation import (
    OUT_OF_MEMORY,
    GenerationCancelled,
    GenerationError,
    MeshResult,
    Shaped,
    refine_mesh,
    run_mesh,
    shape_mesh,
)

GRAPH = Graph(
    nodes={
        "1": {"class_type": "LoadImage", "inputs": {"image": "placeholder.png"}},
        "2": {"class_type": "Shape", "inputs": {"image": ["1", 0]}},
        "3": {"class_type": "SaveGLB", "inputs": {"mesh": ["2", 0]}},
        "4": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    },
    weights={"2": (0.75, "Shaping"), "3": (0.25, "Saving")},
    mesh_node="3",
    crop_node="4",
    loads=("1",),
)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "shark.png"
    path.write_bytes(b"png")
    return path


@pytest.fixture
def finished(fake_comfy):
    entry = {
        "outputs": {
            "3": {"3d": [fake_comfy.write_output("wf_mesh_00001_.glb", b"glb", "meshes")]},
            "4": {"images": [fake_comfy.write_output("wf_crop_00001_.png")]},
        },
        "status": {"status_str": "success", "completed": True, "messages": []},
    }
    fake_comfy.history_entry = entry
    return entry


def run(fake_comfy, image, reports=None, cancelled=lambda: False, **options) -> MeshResult:
    options.setdefault("poll_seconds", 0.05)

    def report(fraction: float, message: str) -> None:
        if reports is not None:
            reports.append((round(fraction, 6), message))

    return run_mesh(
        ComfyClient(fake_comfy.port),
        GRAPH,
        image,
        fake_comfy.output_root,
        report,
        cancelled,
        **options,
    )


VIEWS = Graph(
    nodes={**GRAPH.nodes, "5": {"class_type": "LoadImage", "inputs": {"image": ""}}},
    weights=GRAPH.weights,
    mesh_node="3",
    crop_node="4",
    loads=("1", "5"),
)


def failure(**data: object) -> dict:
    return event(
        "execution_error", **{"prompt_id": PROMPT_ID, "node_id": "2", "node_type": "Shape", **data}
    )


def test_run_mesh_reports_weighted_progress_and_returns_the_files(fake_comfy, image, finished):
    fake_comfy.script = [
        event("execution_start", prompt_id=PROMPT_ID),
        event("execution_cached", nodes=["1"], prompt_id=PROMPT_ID),
        event("executing", node="2", prompt_id=PROMPT_ID),
        event("progress", value=1, max=4, node="2", prompt_id=PROMPT_ID),
        event("progress", value=4, max=4, node="2", prompt_id=PROMPT_ID),
        event("executing", node="3", prompt_id=PROMPT_ID),
        event("executing", node=None, prompt_id=PROMPT_ID),
    ]
    reports: list[tuple[float, str]] = []

    result = run(fake_comfy, image, reports)

    root = fake_comfy.output_root
    assert result == MeshResult(
        glb=root / "meshes" / "wf_mesh_00001_.glb",
        crop=root / "wf_crop_00001_.png",
    )
    assert reports == [
        (0.0, "Uploading the image"),
        (0.0, "Waiting for the engine"),
        (0.0, "Shaping"),
        (0.1875, "Shaping"),
        (0.75, "Shaping"),
        (0.75, "Saving"),
        (1.0, "Saving"),
    ]


def test_run_mesh_queues_the_uploaded_image_with_the_socket_client_id(fake_comfy, image, finished):
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    run(fake_comfy, image)

    prompt = fake_comfy.prompts[0]
    assert prompt["prompt"]["1"]["inputs"]["image"] == "wf_create/shark.png"
    assert prompt["prompt"]["2"] == GRAPH.nodes["2"]
    assert prompt["client_id"] == fake_comfy.client_ids[0]
    assert GRAPH.nodes["1"]["inputs"]["image"] == "placeholder.png"


def test_run_mesh_uploads_each_view_to_its_load(fake_comfy, image, finished, tmp_path):
    back = tmp_path / "back.png"
    back.write_bytes(b"png")
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    run_mesh(
        ComfyClient(fake_comfy.port),
        VIEWS,
        image,
        fake_comfy.output_root,
        lambda fraction, message: None,
        lambda: False,
        views=(back,),
        poll_seconds=0.05,
    )

    prompt = fake_comfy.prompts[0]["prompt"]
    assert prompt["1"]["inputs"]["image"] == "wf_create/shark.png"
    assert prompt["5"]["inputs"]["image"] == "wf_create/view1_back.png"


def test_run_mesh_rejects_views_that_do_not_match_the_loads(fake_comfy, image):
    with pytest.raises(GenerationError, match="2 images"):
        run_mesh(
            ComfyClient(fake_comfy.port),
            VIEWS,
            image,
            fake_comfy.output_root,
            lambda fraction, message: None,
            lambda: False,
        )


def test_run_mesh_counts_cached_nodes_as_finished(fake_comfy, image, finished):
    fake_comfy.script = [
        event("execution_cached", nodes=["1", "2"], prompt_id=PROMPT_ID),
        event("executing", node="3", prompt_id=PROMPT_ID),
        event("execution_success", prompt_id=PROMPT_ID),
    ]
    reports: list[tuple[float, str]] = []

    run(fake_comfy, image, reports)

    assert (0.75, "Saving") in reports


def test_run_mesh_ignores_events_of_other_prompts(fake_comfy, image, finished):
    fake_comfy.script = [
        event("executing", node="2", prompt_id="other"),
        failure(prompt_id="other", exception_message="boom", exception_type="RuntimeError"),
        event("execution_success", prompt_id="other"),
        event("executing", node="3", prompt_id=PROMPT_ID),
        event("execution_success", prompt_id=PROMPT_ID),
    ]
    reports: list[tuple[float, str]] = []

    run(fake_comfy, image, reports)

    assert (0.0, "Saving") in reports
    assert all(message != "Shaping" for _, message in reports)


def test_run_mesh_falls_back_to_history_when_the_socket_drops(fake_comfy, image, finished):
    fake_comfy.after_script = "drop"
    fake_comfy.history_misses = 2
    fake_comfy.script = [event("executing", node="2", prompt_id=PROMPT_ID)]
    reports: list[tuple[float, str]] = []

    result = run(fake_comfy, image, reports)

    assert result.glb.read_bytes() == b"glb"
    assert fake_comfy.history_requests == 3
    assert (0.0, "Shaping") in reports


def test_run_mesh_polls_history_when_the_socket_is_refused(fake_comfy, image, finished):
    fake_comfy.refuse_socket = True
    fake_comfy.history_misses = 1

    result = run(fake_comfy, image)

    assert result.crop.name == "wf_crop_00001_.png"
    assert fake_comfy.history_requests == 2


def test_run_mesh_interrupts_on_cancel(fake_comfy, image):
    fake_comfy.after_script = "hold"
    fake_comfy.script = [event("executing", node="2", prompt_id=PROMPT_ID)]
    reports: list[tuple[float, str]] = []

    with pytest.raises(GenerationCancelled):
        run(fake_comfy, image, reports, cancelled=lambda: (0.0, "Shaping") in reports)

    assert fake_comfy.interrupted == [{"prompt_id": PROMPT_ID}]
    assert fake_comfy.deleted == [PROMPT_ID]
    assert fake_comfy.history_requests == 0


def test_run_mesh_interrupts_on_cancel_while_polling(fake_comfy, image):
    fake_comfy.refuse_socket = True
    fake_comfy.after_script = "hold"
    started = time.monotonic()

    with pytest.raises(GenerationCancelled):
        run(
            fake_comfy,
            image,
            cancelled=lambda: fake_comfy.history_requests >= 1,
            poll_seconds=60.0,
        )

    assert fake_comfy.interrupts == 1
    assert fake_comfy.history_requests == 1
    # Far below the poll interval: the cancel is seen while waiting, not after it.
    assert time.monotonic() - started < 30.0


def test_run_mesh_cancelled_before_queueing_sends_nothing(fake_comfy, image):
    with pytest.raises(GenerationCancelled):
        run(fake_comfy, image, cancelled=lambda: True)

    assert fake_comfy.prompts == []
    assert fake_comfy.interrupts == 0


def test_run_mesh_raises_on_execution_error(fake_comfy, image):
    fake_comfy.after_script = "hold"
    fake_comfy.script = [
        failure(exception_message="weights are broken\n", exception_type="RuntimeError")
    ]

    with pytest.raises(GenerationError) as raised:
        run(fake_comfy, image)

    assert str(raised.value) == "The engine failed at Shape: weights are broken"


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("CUDA out of memory. Tried to allocate 2.00 GiB", "RuntimeError"),
        ("Allocation failed", "torch.OutOfMemoryError"),
    ],
)
def test_run_mesh_explains_out_of_memory(fake_comfy, image, message, kind):
    fake_comfy.after_script = "hold"
    fake_comfy.script = [failure(exception_message=message, exception_type=kind)]

    with pytest.raises(GenerationError) as raised:
        run(fake_comfy, image)

    assert str(raised.value) == "Out of video memory. Close other GPU apps and try again."
    assert str(raised.value) == OUT_OF_MEMORY


def test_run_mesh_raises_the_error_found_in_history(fake_comfy, image):
    fake_comfy.refuse_socket = True
    error = failure(exception_message="bad mesh", exception_type="ValueError")
    fake_comfy.history_entry = {
        "outputs": {},
        "status": {
            "status_str": "error",
            "completed": False,
            "messages": [["execution_start", {}], [error["type"], error["data"]]],
        },
    }

    with pytest.raises(GenerationError, match="The engine failed at Shape: bad mesh"):
        run(fake_comfy, image)


def test_run_mesh_rejects_an_output_outside_the_output_folder(fake_comfy, image, finished):
    finished["outputs"]["3"] = {"3d": [output("escape.glb", "..")]}
    (fake_comfy.output_root.parent / "escape.glb").write_bytes(b"x")
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    with pytest.raises(GenerationError, match="outside"):
        run(fake_comfy, image)


def test_run_mesh_raises_when_an_output_file_is_missing(fake_comfy, image, finished):
    finished["outputs"]["4"] = {"images": [output("gone.png")]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    with pytest.raises(GenerationError, match=r"gone\.png"):
        run(fake_comfy, image)


def test_run_mesh_raises_when_the_engine_saved_no_mesh(fake_comfy, image, finished):
    del finished["outputs"]["3"]
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    with pytest.raises(GenerationError, match="mesh"):
        run(fake_comfy, image)


def test_run_mesh_reads_the_mesh_from_images_when_3d_is_absent(fake_comfy, image, finished):
    finished["outputs"]["3"] = {"images": [fake_comfy.write_output("legacy.glb")]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result = run(fake_comfy, image)

    assert result.glb.name == "legacy.glb"


def test_run_mesh_times_out_and_interrupts(fake_comfy, image):
    fake_comfy.after_script = "hold"

    with pytest.raises(GenerationError, match="did not finish"):
        run(fake_comfy, image, timeout=0.5)

    assert fake_comfy.interrupts == 1


JUDGED = Graph(
    nodes={**GRAPH.nodes, "5": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}}},
    weights=GRAPH.weights,
    mesh_node="3",
    crop_node="4",
    loads=("1",),
    judge_node="5",
)
REFINE = RefineGraph(
    nodes={
        "11": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "12": {"class_type": "Load3DAdvanced", "inputs": {"model_file": ""}},
        "13": {"class_type": "SaveGLB", "inputs": {"mesh": ["12", 0]}},
    },
    weights={"13": (1.0, "Refining")},
    mesh_node="13",
)


@pytest.fixture
def refined(fake_comfy, finished):
    finished["outputs"]["5"] = {"text": ["HARD"]}
    finished["outputs"]["13"] = {"3d": [fake_comfy.write_output("wf_refined_00001_.glb", b"r")]}
    return finished


def run_refined(fake_comfy, image, graph=JUDGED, reports=None, cancelled=lambda: False):
    chosen: list[Refiner] = []

    def refine_with(refiner: Refiner) -> RefineGraph:
        chosen.append(refiner)
        return REFINE

    def report(fraction: float, message: str) -> None:
        if reports is not None:
            reports.append((round(fraction, 6), message))

    result = run_mesh(
        ComfyClient(fake_comfy.port),
        graph,
        image,
        fake_comfy.output_root,
        report,
        cancelled,
        refine_with=refine_with,
        poll_seconds=0.05,
    )
    return result, chosen


def test_refined_run_follows_the_judge_and_frees_memory_between_graphs(fake_comfy, image, refined):
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, chosen = run_refined(fake_comfy, image)

    assert chosen == [Refiner.DIRECT3D]
    assert result == MeshResult(
        glb=fake_comfy.output_root / "wf_refined_00001_.glb",
        crop=fake_comfy.output_root / "wf_crop_00001_.png",
        refiner=Refiner.DIRECT3D,
        unrefined=fake_comfy.output_root / "meshes" / "wf_mesh_00001_.glb",
    )
    assert fake_comfy.frees == [(1, {"unload_models": True, "free_memory": True})]
    second = fake_comfy.prompts[1]["prompt"]
    assert second["11"]["inputs"]["image"] == "wf_create/shark.png"
    # Each run's mesh is uploaded under its run folder's name, so Load3D never reuses another.
    assert second["12"]["inputs"]["model_file"] == "3d/meshes_wf_mesh_00001_.glb"
    assert [upload["filename"] for upload in fake_comfy.uploads] == [
        "shark.png",
        "meshes_wf_mesh_00001_.glb",
    ]


COARSE = replace(
    JUDGED, nodes={**JUDGED.nodes, "6": {"class_type": "SaveGLB", "inputs": {}}}, coarse_node="6"
)


@pytest.mark.parametrize(
    ("verdict", "uploaded"), [("ORGANIC", "wf_coarse_00001_.glb"), ("HARD", "wf_mesh_00001_.glb")]
)
def test_refined_run_gives_hi3d_the_raw_mesh_and_direct3d_the_clean_one(
    fake_comfy, image, refined, verdict, uploaded
):
    refined["outputs"]["5"] = {"text": [verdict]}
    refined["outputs"]["6"] = {"3d": [fake_comfy.write_output("wf_coarse_00001_.glb", b"c")]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, _ = run_refined(fake_comfy, image, graph=COARSE)

    assert fake_comfy.uploads[-1]["filename"].endswith(f"_{uploaded}")
    assert result.unrefined == fake_comfy.output_root / "meshes" / "wf_mesh_00001_.glb"


def test_refined_run_without_a_judge_uses_hi3d(fake_comfy, image, refined):
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, chosen = run_refined(fake_comfy, image, graph=GRAPH)

    assert chosen == [Refiner.HI3D]
    assert result.refiner is Refiner.HI3D


def test_refined_run_splits_progress_between_the_graphs(fake_comfy, image, refined):
    fake_comfy.script = [
        event("executing", node="2", prompt_id=PROMPT_ID),
        event("executing", node="13", prompt_id=PROMPT_ID),
        event("executing", node=None, prompt_id=PROMPT_ID),
    ]
    reports: list[tuple[float, str]] = []

    run_refined(fake_comfy, image, reports=reports)

    fractions = [fraction for fraction, _ in reports]
    assert fractions == sorted(fractions)
    assert (0.4, "Uploading the mesh") in reports
    assert reports[-1] == (1.0, "Refining")
    assert max(fraction for fraction, message in reports if message == "Shaping") <= 0.4


def test_refined_run_cancelled_between_graphs_queues_nothing_more(fake_comfy, image, refined):
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    with pytest.raises(GenerationCancelled):
        run_refined(fake_comfy, image, cancelled=lambda: bool(fake_comfy.frees))

    assert len(fake_comfy.prompts) == 1


def test_refined_run_keeps_the_clean_mesh_when_the_refiner_fails(fake_comfy, image, finished):
    finished["outputs"]["5"] = {"text": ["ORGANIC"]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, chosen = run_refined(fake_comfy, image)

    assert chosen == [Refiner.HI3D]
    assert result.glb == fake_comfy.output_root / "meshes" / "wf_mesh_00001_.glb"
    assert result.refiner is None
    assert "refined mesh" in result.warning


def test_refined_run_keeps_the_clean_mesh_when_the_raw_mesh_is_missing(fake_comfy, image, refined):
    refined["outputs"]["5"] = {"text": ["ORGANIC"]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, _ = run_refined(fake_comfy, image, graph=COARSE)

    assert result.glb == fake_comfy.output_root / "meshes" / "wf_mesh_00001_.glb"
    assert result.refiner is None
    assert "raw mesh" in result.warning
    assert len(fake_comfy.prompts) == 1


FALLBACK = replace(
    JUDGED, nodes={**JUDGED.nodes, "7": {"class_type": "SaveGLB", "inputs": {}}}, fallback_node="7"
)


def test_refined_run_falls_back_on_the_simplified_clean_mesh(fake_comfy, image, refined):
    refined["outputs"]["7"] = {"3d": [fake_comfy.write_output("wf_fallback_00001_.glb", b"f")]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, _ = run_refined(fake_comfy, image, graph=FALLBACK)

    assert result.unrefined == fake_comfy.output_root / "wf_fallback_00001_.glb"
    assert fake_comfy.uploads[-1]["filename"] == "meshes_wf_mesh_00001_.glb"


def test_refined_run_keeps_the_simplified_clean_mesh_when_the_refiner_fails(
    fake_comfy, image, finished
):
    finished["outputs"]["5"] = {"text": ["ORGANIC"]}
    finished["outputs"]["7"] = {"3d": [fake_comfy.write_output("wf_fallback_00001_.glb", b"f")]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    result, _ = run_refined(fake_comfy, image, graph=FALLBACK)

    assert result.glb == fake_comfy.output_root / "wf_fallback_00001_.glb"
    assert result.refiner is None


def test_shape_mesh_keeps_what_the_refiner_needs_for_later(fake_comfy, image, refined):
    refined["outputs"]["5"] = {"text": ["ORGANIC"]}
    refined["outputs"]["6"] = {"3d": [fake_comfy.write_output("wf_coarse_00001_.glb", b"c")]}
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]

    shaped = shape_mesh(
        ComfyClient(fake_comfy.port),
        COARSE,
        image,
        fake_comfy.output_root,
        lambda *_: None,
        lambda: False,
        poll_seconds=0.05,
    )

    assert shaped == Shaped(
        glb=fake_comfy.output_root / "meshes" / "wf_mesh_00001_.glb",
        crop=fake_comfy.output_root / "wf_crop_00001_.png",
        refiner=Refiner.HI3D,
        source=fake_comfy.output_root / "wf_coarse_00001_.glb",
        fallback=fake_comfy.output_root / "meshes" / "wf_mesh_00001_.glb",
    )
    assert len(fake_comfy.prompts) == 1


def test_refine_mesh_refines_a_mesh_shaped_earlier(fake_comfy, image, refined):
    fake_comfy.script = [event("execution_success", prompt_id=PROMPT_ID)]
    shaped = Shaped(glb=image, crop=image, refiner=Refiner.HI3D, source=image, fallback=image)

    result = refine_mesh(
        ComfyClient(fake_comfy.port),
        REFINE,
        image,
        shaped,
        fake_comfy.output_root,
        lambda *_: None,
        lambda: False,
        free=True,
        poll_seconds=0.05,
    )

    assert result.glb == fake_comfy.output_root / "wf_refined_00001_.glb"
    assert result.refiner is Refiner.HI3D
    assert result.unrefined == image
    assert len(fake_comfy.frees) == 1
    assert [upload["filename"] for upload in fake_comfy.uploads] == [
        "shark.png",
        f"{image.parent.name}_shark.png",
    ]


def test_refine_mesh_without_its_raw_mesh_keeps_the_fallback(fake_comfy, image):
    shaped = Shaped(glb=image, crop=image, refiner=Refiner.HI3D, source=None, fallback=image)

    result = refine_mesh(
        ComfyClient(fake_comfy.port),
        REFINE,
        image,
        shaped,
        fake_comfy.output_root,
        lambda *_: None,
        lambda: False,
        free=False,
        poll_seconds=0.05,
    )

    assert result.glb == image
    assert result.refiner is None
    assert "raw mesh" in result.warning
    assert fake_comfy.prompts == []
