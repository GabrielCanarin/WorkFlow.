# The refiner step after Pixal3D: the judge's verdict and the ComfyUI graph that refines the clean
# mesh with Hi3D (organic shapes) or Direct3D (hard shapes), capped at a million faces.
import re
from dataclasses import dataclass
from enum import StrEnum

from .graphs import (
    REFINED_FACE_CAP,
    GraphBuilder,
    Link,
    MeshRequest,
    close_mesh,
    decimate_mesh,
    remesh_resolution,
    sampler,
    save_mesh,
    stage_outputs,
    subject_mask,
)
from .profiles import Profile

# Local to this stage: which refiner made the mesh, read back by the 3D card's label.
REFINER_KEY = "wf_refiner"
_HI3D_STEPS = 25
# 8 steps left pits and torn-looking dents on a lantern's cap; 20 smoothed them at about the
# same total time, since decoding and simplifying the mesh take most of it (real PC tests).
_DIRECT3D_STEPS = 20
_HI3D_AXES = "Y-up (glTF, Trellis2, Pixal3D, Load 3D)"
_DIRECT3D_MODEL = "direct3d_v3_1.1_{}_int8_convrot.safetensors"
# Both refiners leave small holes in thin parts; closing the result as a solid, as AZE did,
# brings a refined dress near its unrefined tunnel count in about 2 s (real PC tests).
# Hi3D's own grid sets the closing grid; Direct3D follows the profile like the base mesh.


class Refiner(StrEnum):
    HI3D = "hi3d"
    DIRECT3D = "direct3d"

    @property
    def label(self) -> str:
        return _LABELS[self]


_LABELS = {Refiner.HI3D: "Hi3D", Refiner.DIRECT3D: "Direct3D"}


@dataclass(frozen=True)
class RefineGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    mesh_node: str


def parse_verdict(text: str | None) -> Refiner:
    # The first of the two answer words decides, whatever wraps it; no judge (the Light profile)
    # or no answer word counts as organic.
    words = re.findall(r"[A-Z]+", (text or "").upper())
    verdict = next((word for word in words if word in {"HARD", "ORGANIC"}), None)
    return Refiner.DIRECT3D if verdict == "HARD" else Refiner.HI3D


def refine_graph(request: MeshRequest, refiner: Refiner, separator: str) -> RefineGraph:
    # ComfyUI names a model in a subfolder with the engine's path separator.
    builder = GraphBuilder()
    # The run fills in the uploaded image and clean mesh before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    mask = subject_mask(builder, image, request.remove_background)
    loaded = builder.add(
        "Load3DAdvanced", {"model_file": "", "viewport_state": {}, "width": 512, "height": 512}
    )
    mesh = builder.add("Get3DComponents", {"model_3d": [loaded, 0]})
    if refiner is Refiner.HI3D:
        refined, resolution = _hi3d(builder, [image, 0], mask, [mesh, 0], request, separator)
    else:
        refined = _direct3d(builder, [image, 0], mask, [mesh, 0], request.seed)
        resolution = remesh_resolution(request.profile)
    closed = close_mesh(builder, refined, resolution)
    decimated = decimate_mesh(builder, [closed, 0], REFINED_FACE_CAP)
    glb = save_mesh(builder, [decimated, 0], request.prefix, "refined")
    return RefineGraph(builder.nodes, builder.normalized_weights(), glb)


def _hi3d(  # noqa: PLR0913, PLR0917 - the refiner's inputs plus the engine's separator
    builder: GraphBuilder,
    image: Link,
    mask: Link,
    mesh: Link,
    request: MeshRequest,
    separator: str,
) -> tuple[Link, int]:
    # Hi3D at 1024 runs its 512 pass and then a 1024 one: about 2 minutes more than 512 alone,
    # for a dress whose lacing, seams and hems the 512 pass blurred (real PC tests).
    two_passes = request.profile is not Profile.LIGHT
    grid = 1024 if two_passes else 512
    dtype = "fp8_e4m3fn" if two_passes else "default"
    dino = _vision(builder, separator.join(("dinov2-large", "model.safetensors")))
    clip = _vision(builder, separator.join(("clip-vit-large-patch14", "model.safetensors")))
    vae = builder.add(
        "Hi3DVAELoader",
        {"vae_name": separator.join(("hi3d", "model.safetensors")), "dtype": "fp32"},
    )
    conditioning = builder.add(
        "Hi3DConditioning",
        {"dino_model": [dino, 0], "clip_model": [clip, 0], "image": image, "mask": mask},
        1,
        "Reading the image",
    )
    inputs: dict = {
        "transformer_512": [_hi3d_transformer(builder, 512, dtype, separator), 0],
        "vae": [vae, 0],
        "conditioning": [conditioning, 0],
        "mesh": mesh,
        "resolution": str(grid),
        "steps": _HI3D_STEPS,
        "seed": request.seed,
        "coarse_mesh_axes": _HI3D_AXES,
        "output_frame": "match input",
        "target_faces": REFINED_FACE_CAP,
        "remove_debris": 0.005,
        "scheduler": "heun",
    }
    if two_passes:
        inputs["transformer_1024"] = [_hi3d_transformer(builder, 1024, dtype, separator), 0]
    refined = builder.add("Hi3DRefineMesh", inputs, 40 if two_passes else 20, "Refining the detail")
    return [refined, 0], grid


def _vision(builder: GraphBuilder, name: str) -> str:
    return builder.add("CLIPVisionLoader", {"clip_name": name}, 1, "Loading the AI")


def _hi3d_transformer(builder: GraphBuilder, resolution: int, dtype: str, separator: str) -> str:
    name = separator.join(("hi3d", f"transformer_{resolution}", "model.safetensors"))
    return builder.add(
        "Hi3DTransformerLoader",
        {"transformer_name": name, "weight_dtype": dtype},
        2,
        "Loading the AI",
    )


def _direct3d(builder: GraphBuilder, image: Link, mask: Link, mesh: Link, seed: int) -> Link:
    dino = _vision(builder, "dino_v3_vit_h_bf16.safetensors")
    stage = builder.add(
        "Direct3DV3Conditioning",
        {
            "clip_vision": [dino, 0],
            "resolution": "1024",
            "mesh": mesh,
            "front_image": image,
            "front_mask": mask,
        },
        1,
        "Reading the image",
    )
    coarse = _direct3d_sampler(builder, 1024, stage, seed, 8, "Refining the detail")
    upsample = builder.add(
        "Direct3DV3UpsampleStage",
        {"positive": [stage, 0], "samples": [coarse, 0], "resolution": "1536"},
    )
    fine = _direct3d_sampler(builder, 1536, upsample, seed, 10, "Refining the fine detail")
    decoded = builder.add("Direct3DV3Decode", {"samples": [fine, 0]}, 4, "Building the mesh")
    return [decoded, 0]


def _direct3d_sampler(  # noqa: PLR0913, PLR0917 - one sampler stage of the cascade
    builder: GraphBuilder, resolution: int, stage: str, seed: int, weight: float, message: str
) -> str:
    model = builder.add(
        "UNETLoader",
        {"unet_name": _DIRECT3D_MODEL.format(resolution), "weight_dtype": "default"},
        2,
        "Loading the AI",
    )
    guidance = stage_outputs(stage)
    inputs = sampler([model, 0], seed, _DIRECT3D_STEPS, "simple", guidance) | {"cfg": 4.0}
    return builder.add("KSampler", inputs, weight, message)


# Hi3D at 512 turned a dress's thin skirt into lace: about 4,000 new tunnels against 125 in the
# unrefined mesh (real PC tests). Real detail such as a lantern's vents adds tens.
_TORN_MARGIN = 500
_TORN_FACTOR = 3


def tore(before: int, after: int) -> bool:
    # Whether refining punched holes through the mesh, from its tunnel counts before and after.
    return after > max(before * _TORN_FACTOR, before + _TORN_MARGIN)
