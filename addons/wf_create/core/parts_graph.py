# ComfyUI API graphs of the Parts card. One frames the subject on white, one has Qwen Image Edit
# draw every waiting picture, one asks the vision model every waiting question, and one frames the
# finished parts for the cards. Each runs all the work of its kind at once, so a model loads once
# per step instead of once per part. The suggestion has its own graph.
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .graphs import GraphBuilder, ask_text, background_remover, vision_model
from .part_prompts import SUGGEST_PROMPT, Subject

MAX_VARIATIONS = 8
# The body, head and hair keep 1024: at 768 the body lost shape (real PC tests). Worn and held
# items drew as well at 768 in about two thirds of the time on a 12 GB card; 640 lost cloth.
PART_SIZE = 1024
ITEM_SIZE = 768
CHECK_SIZE = 960
_UNET = "qwen_image_edit_2511_int8_convrot.safetensors"
_LIGHTNING = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
_TEXT_ENCODER = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
_VAE = "qwen_image_vae.safetensors"
EDIT_STEPS = 4
_SHIFT = 3.1
# A little room around the subject, so the editor sees its whole outline.
_SUBJECT_PAD = 1.12
_PART_PAD = 1.1
_CHECK_PAD = 1.04
_PAIR_SIZE = 640
_NOT_SLUG = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class PartsRequest:
    parts: tuple[str, ...]
    variations: int
    seed: int
    prefix: str
    # Every part on the card, so each part's prompt can name the others to leave out.
    known: tuple[str, ...] = ()
    # Found by Suggest Parts; without it the vision model says what the image shows.
    subject: Subject | None = None

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("Pick at least one part to generate.")
        if any(not part.strip() for part in self.parts):
            raise ValueError("Every part needs a name.")
        if not 1 <= self.variations <= MAX_VARIATIONS:
            raise ValueError(f"Variations must be 1 to {MAX_VARIATIONS}, got {self.variations}.")


@dataclass(frozen=True)
class Question:
    text: str
    # (x, y, width, height) of a close-up of the framed drawing, or None for the whole picture.
    region: tuple[int, int, int, int] | None = None
    # Beside the subject's picture, for questions that compare the two.
    paired: bool = False
    # Room for the answer: a yes or no needs a few tokens, a list of items many more.
    tokens: int = 8


@dataclass(frozen=True)
class EditSpec:
    prompt: str
    count: int
    seed: int
    prefix: str
    label: str
    # A second picture beside image 1, the mannequin for a person's body.
    second: bool = False
    size: int = PART_SIZE
    # (x, y, side) of image 1 to draw from, enlarged: a close-up of a small part.
    region: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class ImageGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    # Per job: the LoadImage nodes to fill and the SaveImage node of its images.
    loads: tuple[tuple[str, ...], ...]
    saves: tuple[str, ...]


@dataclass(frozen=True)
class AskGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    image_nodes: tuple[str, ...]
    reference_node: str | None
    # Per picture, one answer node per question.
    answer_nodes: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class SuggestGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    text_node: str


def part_slug(name: str) -> str:
    # File names of a part's images, so the meshes made from them are named after the part.
    return _NOT_SLUG.sub("_", name.lower()).strip("_") or "part"


def suggest_graph() -> SuggestGraph:
    builder = GraphBuilder()
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    scaled = builder.add(
        "ImageScaleToTotalPixels",
        {"image": [image, 0], "upscale_method": "area", "megapixels": 1.0, "resolution_steps": 1},
    )
    model = vision_model(builder, "Loading the AI")
    text = ask_text(builder, model, SUGGEST_PROMPT, [scaled, 0], 128, 3, "Looking for parts")
    return SuggestGraph(builder.nodes, builder.normalized_weights(), text)


def frame_graph(prefix: str) -> ImageGraph:
    # The subject cut out and framed on white: every drawing and question starts from it.
    builder = GraphBuilder()
    image = builder.add("LoadImage", {"image": ""})
    remover = background_remover(builder)
    framed = cut_out(builder, [image, 0], remover, PART_SIZE, _SUBJECT_PAD)
    save = builder.add(
        "SaveImage", {"images": [framed, 0], "filename_prefix": f"{prefix}source"}, 1, "Framing"
    )
    return ImageGraph(builder.nodes, builder.normalized_weights(), ((image,),), (save,))


def edit_graph(edits: Sequence[EditSpec]) -> ImageGraph:
    # Every drawing waiting in one graph: the editor and its text encoder load once for all of
    # them instead of swapping with the vision model between parts.
    if not edits:
        raise ValueError("Draw at least one picture.")
    builder = GraphBuilder()
    model, encoder, vae = image_editor(builder)
    loads, saves = [], []
    for edit in edits:
        job_loads, save = _edit(builder, edit, model, encoder, vae)
        loads.append(job_loads)
        saves.append(save)
    return ImageGraph(builder.nodes, builder.normalized_weights(), tuple(loads), tuple(saves))


def image_editor(
    builder: GraphBuilder, loras: Sequence[tuple[str, float]] = ()
) -> tuple[str, str, str]:
    # Qwen Image Edit with its 4 step LoRA and any extra LoRAs: the model, text encoder and VAE.
    unet = builder.add(
        "UNETLoader", {"unet_name": _UNET, "weight_dtype": "default"}, 2, "Loading the AI"
    )
    model = unet
    for name, strength in ((_LIGHTNING, 1.0), *loras):
        model = builder.add(
            "LoraLoaderModelOnly",
            {"model": [model, 0], "lora_name": name, "strength_model": strength},
        )
    shifted = builder.add("ModelSamplingAuraFlow", {"model": [model, 0], "shift": _SHIFT})
    guided = builder.add("CFGNorm", {"model": [shifted, 0], "strength": 1.0})
    encoder = builder.add(
        "CLIPLoader", {"clip_name": _TEXT_ENCODER, "type": "qwen_image"}, 1, "Loading the AI"
    )
    vae = builder.add("VAELoader", {"vae_name": _VAE})
    return guided, encoder, vae


def _edit(
    builder: GraphBuilder, edit: EditSpec, model: str, encoder: str, vae: str
) -> tuple[tuple[str, ...], str]:
    image = builder.add("LoadImage", {"image": ""})
    loads = [image]
    if edit.region is not None:
        x, y, side = edit.region
        crop = builder.add(
            "ImageCrop", {"image": [image, 0], "width": side, "height": side, "x": x, "y": y}
        )
        image = builder.add(
            "ImageScale",
            {
                "image": [crop, 0],
                "upscale_method": "lanczos",
                "width": edit.size,
                "height": edit.size,
                "crop": "disabled",
            },
        )
    images = {"image1": [image, 0]}
    if edit.second:
        # Without the VAE the second image only guides the text; the first stays the only latent
        # reference, so a mannequin shapes the body without being copied into it.
        extra = builder.add("LoadImage", {"image": ""})
        images["image2"] = [extra, 0]
        loads.append(extra)
    reference = builder.add("VAEEncode", {"pixels": [image, 0], "vae": [vae, 0]})
    text = builder.add(
        "TextEncodeQwenImageEditPlus", {"clip": [encoder, 0], "prompt": edit.prompt} | images
    )
    referenced = builder.add(
        "ReferenceLatent", {"conditioning": [text, 0], "latent": [reference, 0]}
    )
    positive = builder.add(
        "FluxKontextMultiReferenceLatentMethod",
        {"conditioning": [referenced, 0], "reference_latents_method": "index_timestep_zero"},
    )
    negative = builder.add("ConditioningZeroOut", {"conditioning": [text, 0]})
    latent = builder.add(
        "EmptySD3LatentImage",
        {"width": edit.size, "height": edit.size, "batch_size": edit.count},
    )
    sampled = builder.add(
        "KSampler",
        {
            "model": [model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "latent_image": [latent, 0],
            "seed": edit.seed,
            "steps": EDIT_STEPS,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        2 * edit.count,
        edit.label,
    )
    decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [vae, 0]})
    save = builder.add("SaveImage", {"images": [decoded, 0], "filename_prefix": edit.prefix})
    return tuple(loads), save


def ask_graph(asks: Sequence[tuple[Sequence[Question], bool]]) -> AskGraph:
    # Every question about every waiting picture in one graph, so the vision model loads once.
    # Each ask is its questions and whether the picture is cut out and framed first.
    if not asks or not all(questions for questions, _ in asks):
        raise ValueError("Ask at least one question.")
    builder = GraphBuilder()
    model = vision_model(builder, "Loading the AI")
    remover = background_remover(builder) if any(framed for _, framed in asks) else None
    reference = None
    if any(question.paired for questions, _ in asks for question in questions):
        reference = builder.add("LoadImage", {"image": ""})
    images, answers = [], []
    for questions, framed in asks:
        image = builder.add("LoadImage", {"image": ""})
        images.append(image)
        picture = [image, 0]
        if framed and remover is not None:
            picture = [cut_out(builder, picture, remover, CHECK_SIZE, _CHECK_PAD), 0]
        pair = None
        if reference is not None and any(question.paired for question in questions):
            pair = [_side_by_side(builder, [reference, 0], picture), 0]
        answers.append(
            tuple(_answer(builder, model, question, picture, pair) for question in questions)
        )
    return AskGraph(
        builder.nodes, builder.normalized_weights(), tuple(images), reference, tuple(answers)
    )


def _answer(
    builder: GraphBuilder, model: str, question: Question, picture: list, pair: list | None
) -> str:
    source = pair if question.paired else picture
    if question.region is not None:
        x, y, width, height = question.region
        crop = builder.add(
            "ImageCrop", {"image": picture, "width": width, "height": height, "x": x, "y": y}
        )
        source = [crop, 0]
    return ask_text(builder, model, question.text, source, question.tokens, 1, "Checking")


def finish_graph(jobs: Sequence[tuple[int, str]]) -> ImageGraph:
    # Each finished drawing framed on its own, saved under its part's name for the Part card.
    # A job is the part's image count and file prefix; one save per image, in order.
    builder = GraphBuilder()
    remover = background_remover(builder)
    loads, saves = [], []
    for count, prefix in jobs:
        for _ in range(count):
            image = builder.add("LoadImage", {"image": ""})
            framed = cut_out(builder, [image, 0], remover, PART_SIZE, _PART_PAD)
            loads.append((image,))
            saves.append(
                builder.add(
                    "SaveImage", {"images": [framed, 0], "filename_prefix": prefix}, 1, "Framing"
                )
            )
    return ImageGraph(builder.nodes, builder.normalized_weights(), tuple(loads), tuple(saves))


def cut_out(builder: GraphBuilder, image: list, remover: str, size: int, pad: float) -> str:
    mask = builder.add("RemoveBackground", {"bg_removal_model": [remover, 0], "image": image})
    return builder.add(
        "ImageCropToMask",
        {
            "images": image,
            "masks": [mask, 0],
            "width": size,
            "height": size,
            "pad_factor": pad,
            "grow_mask": 0,
            "background": "#ffffff",
        },
    )


def _side_by_side(builder: GraphBuilder, left: list, right: list) -> str:
    scaled = [
        builder.add(
            "ImageScale",
            {
                "image": image,
                "upscale_method": "area",
                "width": _PAIR_SIZE,
                "height": _PAIR_SIZE,
                "crop": "disabled",
            },
        )
        for image in (left, right)
    ]
    return builder.add(
        "ImageStitch",
        {
            "image1": [scaled[0], 0],
            "image2": [scaled[1], 0],
            "direction": "right",
            "match_image_size": True,
            "spacing_width": 16,
            "spacing_color": "white",
        },
    )
