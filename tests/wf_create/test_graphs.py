import json
from pathlib import Path

import pytest

from wf_create.core.graphs import REFINED_FACE_CAP, MeshRequest, check_graph, image_to_mesh
from wf_create.core.profiles import Profile
from wf_create.core.sides import View

OBJECT_INFO = json.loads((Path(__file__).parent / "data" / "object_info.json").read_text())


def request(**changes) -> MeshRequest:
    values = {
        "remove_background": True,
        "final_faces": 30_000,
        "seed": 7,
        "prefix": "wf_create/run_1/",
        "profile": Profile.STANDARD,
    }
    return MeshRequest(**(values | changes))


def nodes_of(nodes: dict[str, dict], class_type: str) -> list[dict]:
    return [node for node in nodes.values() if node["class_type"] == class_type]


def only(nodes: dict[str, dict], class_type: str) -> dict:
    (node,) = nodes_of(nodes, class_type)
    return node


def node_id(nodes: dict[str, dict], class_type: str) -> str:
    (identifier,) = [key for key, node in nodes.items() if node["class_type"] == class_type]
    return identifier


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize("remove_background", [True, False])
def test_graph_passes_the_engine_check_for_every_profile(profile, remove_background):
    graph = image_to_mesh(request(profile=profile, remove_background=remove_background))

    assert check_graph(graph.nodes, OBJECT_INFO) == []


def test_graph_without_background_removal_uses_the_inverted_image_alpha():
    # LoadImage gives 1 - alpha as its mask, so the subject is 0 until it is inverted.
    graph = image_to_mesh(request(remove_background=False))

    load_image = node_id(graph.nodes, "LoadImage")
    invert = node_id(graph.nodes, "InvertMask")
    assert nodes_of(graph.nodes, "RemoveBackground") == []
    assert nodes_of(graph.nodes, "LoadBackgroundRemovalModel") == []
    assert graph.nodes[invert]["inputs"]["mask"] == [load_image, 1]
    assert only(graph.nodes, "ImageCropToMask")["inputs"]["masks"] == [invert, 0]


@pytest.mark.parametrize("remove_background", [True, False])
def test_graph_saves_only_the_crop_and_the_mesh(remove_background):
    graph = image_to_mesh(request(remove_background=remove_background))

    saved = {node["inputs"]["filename_prefix"] for node in nodes_of(graph.nodes, "SaveImage")}
    assert saved == {"wf_create/run_1/crop"}


def test_graph_with_background_removal_crops_with_the_removed_mask():
    graph = image_to_mesh(request(remove_background=True))

    remover = node_id(graph.nodes, "RemoveBackground")
    assert only(graph.nodes, "ImageCropToMask")["inputs"]["masks"] == [remover, 0]


def test_graph_decimates_to_the_final_faces():
    graph = image_to_mesh(request(final_faces=12_345))

    decimate = only(graph.nodes, "DecimateMesh")["inputs"]
    assert decimate["target_face_count"] == 12_345
    assert decimate["placement_mode"] == "midpoint"


def test_graph_standard_upsamples_to_1024():
    graph = image_to_mesh(request(profile=Profile.STANDARD))

    upsample = only(graph.nodes, "Trellis2UpsampleStage")["inputs"]
    assert upsample["target_resolution"] == 1024
    assert only(graph.nodes, "RemeshMesh")["inputs"]["resolution"] == 768


def test_graph_strong_upsamples_to_1536():
    graph = image_to_mesh(request(profile=Profile.STRONG))

    upsample = only(graph.nodes, "Trellis2UpsampleStage")["inputs"]
    assert upsample["target_resolution"] == 1536
    assert only(graph.nodes, "RemeshMesh")["inputs"]["resolution"] == 1024


def test_graph_light_skips_upsample():
    graph = image_to_mesh(request(profile=Profile.LIGHT))

    shape_sampler = only(graph.nodes, "VaeDecodeShapeTrellis")["inputs"]["samples"][0]
    assert nodes_of(graph.nodes, "Trellis2UpsampleStage") == []
    assert len(nodes_of(graph.nodes, "KSampler")) == 2
    assert graph.nodes[shape_sampler]["inputs"]["seed"] == 7
    assert only(graph.nodes, "RemeshMesh")["inputs"]["resolution"] == 512


def test_graph_saves_glb_and_crop_with_the_prefix():
    graph = image_to_mesh(request(prefix="wf_create/run_9/"))

    glb = graph.nodes[graph.mesh_node]
    crop = graph.nodes[graph.crop_node]
    assert glb["class_type"] == "SaveGLB"
    assert glb["inputs"]["filename_prefix"] == "wf_create/run_9/mesh"
    assert glb["inputs"]["mesh"] == [node_id(graph.nodes, "DecimateMesh"), 0]
    assert crop["class_type"] == "SaveImage"
    assert crop["inputs"]["filename_prefix"] == "wf_create/run_9/crop"
    assert crop["inputs"]["images"] == [node_id(graph.nodes, "ImageCropToMask"), 0]


def test_graph_leaves_the_image_name_to_the_upload():
    graph = image_to_mesh(request())

    assert only(graph.nodes, "LoadImage")["inputs"]["image"] == ""


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize("remove_background", [True, False])
def test_weights_cover_only_existing_nodes_and_sum_to_one(profile, remove_background):
    graph = image_to_mesh(request(profile=profile, remove_background=remove_background))

    assert set(graph.weights) <= set(graph.nodes)
    assert sum(weight for weight, _ in graph.weights.values()) == pytest.approx(1.0)
    assert all(message for _, message in graph.weights.values())


def test_weights_give_the_strong_upsample_more_time():
    standard = image_to_mesh(request(profile=Profile.STANDARD))
    strong = image_to_mesh(request(profile=Profile.STRONG))

    standard_share = standard.weights[node_id(standard.nodes, "VaeDecodeShapeTrellis")][0]
    strong_share = strong.weights[node_id(strong.nodes, "VaeDecodeShapeTrellis")][0]
    assert strong_share < standard_share


@pytest.mark.parametrize("final_faces", [0, -5])
def test_mesh_request_rejects_non_positive_faces(final_faces):
    with pytest.raises(ValueError, match=str(final_faces)):
        request(final_faces=final_faces)


def test_check_graph_reports_unknown_class():
    nodes = {"1": {"class_type": "MakeMagic", "inputs": {}}}

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == ["Node 1 uses unknown class 'MakeMagic'."]


def test_check_graph_reports_unknown_input():
    inputs = {"batch_size": 1, "width": 4}
    nodes = {"1": {"class_type": "EmptyTrellis2LatentStructure", "inputs": inputs}}

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == ["Node 1 (EmptyTrellis2LatentStructure) has unknown input 'width'."]


def test_check_graph_reports_missing_required_input():
    nodes = {"1": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {}}}

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == [
        "Node 1 (EmptyTrellis2LatentStructure) is missing required input 'batch_size'."
    ]


def test_check_graph_reports_bad_combo_value():
    nodes = {"1": {"class_type": "LoadMoGeModel", "inputs": {"model_name": "moge_1.pt"}}}

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == ["Node 1 (LoadMoGeModel) input 'model_name' has unknown value 'moge_1.pt'."]


def test_check_graph_accepts_any_name_for_an_empty_combo():
    nodes = {"1": {"class_type": "LoadImage", "inputs": {"image": "anything.png"}}}

    assert check_graph(nodes, OBJECT_INFO) == []


def test_check_graph_reports_dangling_link():
    nodes = {
        "1": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "a", "images": ["9", 0]}},
        "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "b", "images": ["1", 3]}},
    }

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == [
        "Node 2 (SaveImage) input 'images' links to missing node 9.",
        "Node 3 (SaveImage) input 'images' links to missing output 3 of node 1.",
    ]


def test_check_graph_reports_a_link_of_the_wrong_type():
    nodes = {
        "1": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "a", "images": ["1", 0]}},
    }

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == ["Node 2 (SaveImage) input 'images' expects IMAGE, got LATENT."]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("twelve", "Node 1 (EmptyTrellis2LatentStructure) input 'batch_size' expects INT."),
        (True, "Node 1 (EmptyTrellis2LatentStructure) input 'batch_size' expects INT."),
    ],
)
def test_check_graph_reports_a_value_of_the_wrong_type(value, expected):
    nodes = {"1": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": value}}}

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == [expected]


def test_check_graph_accepts_the_fields_of_a_dynamic_combo():
    nodes = {
        "1": {
            "class_type": "DecimateMesh",
            "inputs": {
                "mesh": ["2", 0],
                "target_face_count": 100,
                "placement_mode": "qem",
                "placement_mode.clamp_v_to_edge": True,
                "placement_mode.feature_edge_min_dihedral_deg": 30.0,
                "placement_mode.feature_edge_quadric_weight": 1.0,
                "placement_mode.line_quadric_weight": 1.0,
            },
        },
        "2": {
            "class_type": "VaeDecodeShapeTrellis",
            "inputs": {"samples": ["3", 0], "vae": ["4", 0]},
        },
        "3": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "pixel_space"}},
    }

    assert check_graph(nodes, OBJECT_INFO) == []


def test_check_graph_reports_a_field_of_another_dynamic_key():
    inputs = {
        "mesh": ["2", 0],
        "target_face_count": 100,
        "placement_mode": "midpoint",
        "placement_mode.qef": False,
    }
    nodes = {
        "1": {"class_type": "DecimateMesh", "inputs": inputs},
        "2": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
    }

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == [
        "Node 1 (DecimateMesh) input 'mesh' expects MESH, got LATENT.",
        "Node 1 (DecimateMesh) has unknown input 'placement_mode.qef'.",
    ]


def test_check_graph_reports_a_missing_field_of_the_chosen_dynamic_key():
    nodes = {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": "pixel_space"}},
        "2": {
            "class_type": "VaeDecodeShapeTrellis",
            "inputs": {"samples": ["3", 0], "vae": ["1", 0]},
        },
        "3": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
        "4": {
            "class_type": "DecimateMesh",
            "inputs": {
                "mesh": ["2", 0],
                "target_face_count": 100,
                "placement_mode": "qem",
            },
        },
    }

    problems = check_graph(nodes, OBJECT_INFO)

    assert problems == [
        f"Node 4 (DecimateMesh) is missing required input 'placement_mode.{field}'."
        for field in (
            "clamp_v_to_edge",
            "feature_edge_min_dihedral_deg",
            "feature_edge_quadric_weight",
            "line_quadric_weight",
        )
    ]


@pytest.mark.parametrize("profile", list(Profile))
def test_graph_uses_the_template_sampling_schedule(profile):
    graph = image_to_mesh(request(profile=profile))

    steps = [node["inputs"]["steps"] for node in nodes_of(graph.nodes, "KSampler")]
    assert steps == ([12, 20, 12] if profile is not Profile.LIGHT else [12, 20])


SEVERAL_VIEWS = (View.FRONT, View.BACK, View.LEFT)


def test_graph_with_views_passes_the_engine_check():
    graph = image_to_mesh(request(views=SEVERAL_VIEWS, refine=True))

    assert check_graph(graph.nodes, OBJECT_INFO) == []


def test_graph_with_views_loads_one_image_per_view_in_order():
    graph = image_to_mesh(request(views=SEVERAL_VIEWS))

    assert len(graph.loads) == 3
    assert all(graph.nodes[load]["class_type"] == "LoadImage" for load in graph.loads)
    assert len(nodes_of(graph.nodes, "LoadImage")) == 3


def test_graph_with_views_wires_each_view_to_its_pixal3d_side():
    graph = image_to_mesh(request(views=SEVERAL_VIEWS))

    conditioning = only(graph.nodes, "Pixal3DMultiViewConditioning")["inputs"]
    assert {"front", "back", "right"} <= set(conditioning)
    assert "left" not in conditioning
    assert nodes_of(graph.nodes, "Pixal3DConditioning") == []


def test_graph_with_views_frames_every_view_with_one_common_mask():
    graph = image_to_mesh(request(views=SEVERAL_VIEWS))

    masks = {tuple(node["inputs"]["masks"]) for node in nodes_of(graph.nodes, "ImageCropToMask")}
    assert len(masks) == 1
    assert len(nodes_of(graph.nodes, "MaskComposite")) == 2


def test_graph_with_views_saves_the_crop_of_the_first_view():
    graph = image_to_mesh(request(views=SEVERAL_VIEWS))

    crop = graph.nodes[graph.nodes[graph.crop_node]["inputs"]["images"][0]]
    conditioning = only(graph.nodes, "Pixal3DMultiViewConditioning")["inputs"]
    assert crop["class_type"] == "ImageCropToMask"
    assert conditioning["front"] == graph.nodes[graph.crop_node]["inputs"]["images"]


def test_graph_with_one_view_is_the_single_image_graph():
    graph = image_to_mesh(request(views=(View.BACK,)))

    assert nodes_of(graph.nodes, "Pixal3DMultiViewConditioning") == []
    assert len(graph.loads) == 1


def test_mesh_request_rejects_views_out_of_order():
    with pytest.raises(ValueError, match="order"):
        request(views=(View.BACK, View.FRONT))


@pytest.mark.parametrize("refine", [False, True])
def test_graph_smooths_its_remeshes_lightly(refine):
    # 20 smoothing passes turned the mesh to putty; 2 still clear the voxel steps.
    graph = image_to_mesh(request(refine=refine))

    remeshes = nodes_of(graph.nodes, "RemeshMesh")
    assert remeshes
    assert {node["inputs"]["smooth_iters"] for node in remeshes} == {2}


def test_refining_graph_also_saves_the_clean_mesh_cut_like_a_refined_one():
    graph = image_to_mesh(request(refine=True))

    save = graph.nodes[graph.fallback_node]
    decimate = graph.nodes[save["inputs"]["mesh"][0]]
    assert save["class_type"] == "SaveGLB"
    assert decimate["class_type"] == "DecimateMesh"
    assert decimate["inputs"]["target_face_count"] == REFINED_FACE_CAP


def test_graph_without_refining_needs_no_fallback():
    assert image_to_mesh(request()).fallback_node is None
