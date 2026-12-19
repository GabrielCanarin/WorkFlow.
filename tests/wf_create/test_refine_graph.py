import pytest
from test_graphs import OBJECT_INFO, node_id, nodes_of, only, request

from wf_create.core.graphs import JUDGE_MODEL, check_graph, image_to_mesh, uses_judge
from wf_create.core.profiles import Profile
from wf_create.core.refine import (
    REFINED_FACE_CAP,
    Refiner,
    parse_verdict,
    refine_graph,
)

WINDOWS = "\\"


@pytest.mark.parametrize(
    ("text", "refiner"),
    [
        ("HARD", Refiner.DIRECT3D),
        (" hard.\n", Refiner.DIRECT3D),
        ("Hard, metal", Refiner.DIRECT3D),
        ("ORGANIC", Refiner.HI3D),
        ("", Refiner.HI3D),
        ("I am not sure", Refiner.HI3D),
        ("HARDWARE", Refiner.HI3D),
        ('"HARD"', Refiner.DIRECT3D),
        ("**Hard**", Refiner.DIRECT3D),
        ("Answer: HARD", Refiner.DIRECT3D),
        ("ORGANIC, not hard", Refiner.HI3D),
        (None, Refiner.HI3D),
    ],
)
def test_parse_verdict_counts_anything_but_hard_as_organic(text, refiner):
    assert parse_verdict(text) is refiner


def test_only_light_skips_the_judge():
    assert [uses_judge(profile) for profile in Profile] == [False, True, True]


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize("remove_background", [True, False])
def test_refining_mesh_graph_passes_the_engine_check(profile, remove_background):
    graph = image_to_mesh(
        request(profile=profile, remove_background=remove_background, refine=True)
    )
    assert check_graph(graph.nodes, OBJECT_INFO) == []


def test_refining_mesh_graph_saves_the_clean_mesh_without_decimating():
    graph = image_to_mesh(request(refine=True))
    saved = graph.nodes[graph.mesh_node]
    clean = graph.nodes[saved["inputs"]["mesh"][0]]
    assert clean["class_type"] == "RemeshMesh"
    assert clean["inputs"]["sign_mode"] == "solid"


@pytest.mark.parametrize("profile", list(Profile))
def test_refining_mesh_graph_also_saves_the_raw_512_mesh_for_hi3d(profile):
    graph = image_to_mesh(request(refine=True, profile=profile))
    coarse = graph.nodes[graph.coarse_node]
    assert coarse["class_type"] == "SaveGLB"
    assert coarse["inputs"]["filename_prefix"] == "wf_create/run_1/coarse"
    decoder = graph.nodes[coarse["inputs"]["mesh"][0]]
    assert decoder["class_type"] == "VaeDecodeShapeTrellis"
    shape = graph.nodes[decoder["inputs"]["samples"][0]]
    assert graph.nodes[shape["inputs"]["positive"][0]]["class_type"] == "Trellis2ShapeStage"


def test_mesh_graph_without_refine_saves_no_raw_mesh():
    assert image_to_mesh(request()).coarse_node is None


def test_refining_mesh_graph_judges_the_crop_on_standard_and_strong():
    graph = image_to_mesh(request(refine=True))
    generate = only(graph.nodes, "TextGenerate")
    assert generate["inputs"]["image"] == [node_id(graph.nodes, "ImageCropToMask"), 0]
    assert generate["inputs"]["sampling_mode"] == "off"
    assert only(graph.nodes, "CLIPLoader")["inputs"]["clip_name"] == JUDGE_MODEL
    assert graph.judge_node == node_id(graph.nodes, "PreviewAny")


def test_refining_mesh_graph_has_no_judge_on_light():
    graph = image_to_mesh(request(refine=True, profile=Profile.LIGHT))
    assert graph.judge_node is None
    assert nodes_of(graph.nodes, "TextGenerate") == []


def test_mesh_graph_without_refine_has_no_judge():
    graph = image_to_mesh(request())
    assert graph.judge_node is None
    assert nodes_of(graph.nodes, "TextGenerate") == []


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize("refiner", list(Refiner))
@pytest.mark.parametrize("remove_background", [True, False])
def test_refine_graph_passes_the_engine_check(profile, refiner, remove_background):
    graph = refine_graph(
        request(profile=profile, remove_background=remove_background), refiner, WINDOWS
    )
    assert check_graph(graph.nodes, OBJECT_INFO) == []
    assert graph.nodes[graph.mesh_node]["class_type"] == "SaveGLB"
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)


def test_refine_graph_leaves_the_image_and_mesh_names_to_the_upload():
    graph = refine_graph(request(), Refiner.HI3D, WINDOWS)
    assert only(graph.nodes, "LoadImage")["inputs"]["image"] == ""
    assert only(graph.nodes, "Load3DAdvanced")["inputs"]["model_file"] == ""


@pytest.mark.parametrize(
    ("profile", "resolution", "transformers", "dtype"),
    [
        (Profile.LIGHT, "512", 1, "default"),
        (Profile.STANDARD, "1024", 2, "fp8_e4m3fn"),
        (Profile.STRONG, "1024", 2, "fp8_e4m3fn"),
    ],
)
def test_hi3d_resolution_and_precision_follow_the_profile(profile, resolution, transformers, dtype):
    graph = refine_graph(request(profile=profile), Refiner.HI3D, WINDOWS)
    refine = only(graph.nodes, "Hi3DRefineMesh")["inputs"]
    loaders = nodes_of(graph.nodes, "Hi3DTransformerLoader")
    assert refine["resolution"] == resolution
    assert refine["target_faces"] == REFINED_FACE_CAP
    assert len(loaders) == transformers
    assert {loader["inputs"]["weight_dtype"] for loader in loaders} == {dtype}
    assert ("transformer_1024" in refine) is (transformers == 2)


def test_direct3d_runs_1024_then_1536():
    graph = refine_graph(request(), Refiner.DIRECT3D, WINDOWS)
    models = [node["inputs"]["unet_name"] for node in nodes_of(graph.nodes, "UNETLoader")]
    assert models == [
        "direct3d_v3_1.1_1024_int8_convrot.safetensors",
        "direct3d_v3_1.1_1536_int8_convrot.safetensors",
    ]
    saved = graph.nodes[graph.mesh_node]
    assert saved["inputs"]["filename_prefix"] == "wf_create/run_1/refined"


@pytest.mark.parametrize("refiner", list(Refiner))
def test_refined_mesh_is_closed_as_a_solid_then_decimated_to_the_cap(refiner):
    graph = refine_graph(request(), refiner, WINDOWS)
    last = "Hi3DRefineMesh" if refiner is Refiner.HI3D else "Direct3DV3Decode"
    refined = node_id(graph.nodes, last)
    close = only(graph.nodes, "RemeshMesh")["inputs"]
    assert close["mesh"] == [refined, 0]
    assert close["sign_mode"] == "solid"
    assert close["band"] == 1.0
    assert close["smooth_iters"] == 2
    decimate = only(graph.nodes, "DecimateMesh")["inputs"]
    assert decimate["mesh"] == [node_id(graph.nodes, "RemeshMesh"), 0]
    assert decimate["target_face_count"] == REFINED_FACE_CAP
    saved = graph.nodes[graph.mesh_node]
    assert saved["inputs"]["mesh"] == [node_id(graph.nodes, "DecimateMesh"), 0]


@pytest.mark.parametrize(
    ("profile", "refiner", "resolution"),
    [
        (Profile.LIGHT, Refiner.HI3D, 512),
        (Profile.STANDARD, Refiner.HI3D, 1024),
        (Profile.STRONG, Refiner.HI3D, 1024),
        (Profile.LIGHT, Refiner.DIRECT3D, 512),
        (Profile.STANDARD, Refiner.DIRECT3D, 768),
        (Profile.STRONG, Refiner.DIRECT3D, 1024),
    ],
)
def test_closing_resolution_follows_the_refiner_and_profile(profile, refiner, resolution):
    graph = refine_graph(request(profile=profile), refiner, WINDOWS)
    assert only(graph.nodes, "RemeshMesh")["inputs"]["resolution"] == resolution


def test_refine_graph_names_subfolder_models_with_the_engine_separator():
    graph = refine_graph(request(profile=Profile.STRONG), Refiner.HI3D, "/")
    names = [
        value
        for node in graph.nodes.values()
        for key, value in node["inputs"].items()
        if key in {"clip_name", "transformer_name", "vae_name"}
    ]
    assert names == [
        "dinov2-large/model.safetensors",
        "clip-vit-large-patch14/model.safetensors",
        "hi3d/model.safetensors",
        "hi3d/transformer_512/model.safetensors",
        "hi3d/transformer_1024/model.safetensors",
    ]
