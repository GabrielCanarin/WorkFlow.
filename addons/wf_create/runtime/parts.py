# Runs the Parts card on the engine: the loop in part_agent decides what to draw and ask, and the
# tools here turn each batch into one graph. Every picture is uploaded once.
from collections.abc import Sequence
from pathlib import Path

from ..core.part_prompts import Suggestion, parse_suggestion
from ..core.parts_graph import (
    EditSpec,
    ImageGraph,
    PartsRequest,
    SuggestGraph,
    ask_graph,
    edit_graph,
    finish_graph,
    frame_graph,
    part_slug,
)
from .comfy import ComfyClient
from .files import Cancelled
from .generation import check_cancel, filled, output_files, run_graph, text_output
from .jobs import Report
from .part_agent import Ask, Drawer, Edit, part_key, run_tasks

DRAFT_FOLDER = "drafts/"


class EngineTools:
    def __init__(  # noqa: PLR0913, PLR0917 - one run's context plus the engine's knobs
        self,
        client: ComfyClient,
        image: Path,
        base_body: Path,
        output_root: Path,
        prefix: str,
        cancelled: Cancelled,
        knobs: dict,
    ) -> None:
        self.client = client
        self.image = image
        self.base_body = base_body
        self.output_root = output_root
        self.prefix = prefix
        self.cancelled = cancelled
        self.knobs = knobs
        # Where the running graph's own progress goes: the run's bar between two marks.
        self.report: Report = lambda fraction, message: None
        self._uploaded: dict[Path, str] = {}
        self._reference: Path | None = None
        self._edits = 0

    def reference(self) -> Path:
        if self._reference is None:
            graph = frame_graph(f"{self.prefix}{DRAFT_FOLDER}")
            (self._reference,) = self._images(graph, [[self.image]], "framed subject")[0]
        return self._reference

    def mannequin(self) -> Path:
        return self.base_body

    def edit(self, edits: Sequence[Edit]) -> list[list[Path]]:
        specs = []
        for edit in edits:
            self._edits += 1
            prefix = f"{self.prefix}{DRAFT_FOLDER}edit_{self._edits}"
            specs.append(
                EditSpec(
                    edit.prompt,
                    edit.count,
                    edit.seed,
                    prefix,
                    edit.label,
                    edit.second is not None,
                    edit.size,
                    edit.region,
                )
            )
        images = [
            [edit.image] if edit.second is None else [edit.image, edit.second] for edit in edits
        ]
        return self._images(edit_graph(specs), images, "drawing")

    def ask(self, asks: Sequence[Ask]) -> list[list[str]]:
        graph = ask_graph([(ask.questions, ask.framed) for ask in asks])
        nodes = graph.nodes
        for node, ask in zip(graph.image_nodes, asks, strict=True):
            nodes = _with_image(nodes, node, self._upload(ask.image))
        if graph.reference_node is not None:
            nodes = _with_image(nodes, graph.reference_node, self._upload(self.reference()))
        outputs = self._run(nodes, graph.weights)
        return [
            [text_output(outputs, node) or "" for node in answers] for answers in graph.answer_nodes
        ]

    def finish(self, parts: Sequence[tuple[str, list[Path]]]) -> list[list[Path]]:
        # Every part's drawings framed in one graph; the result keeps the parts' order.
        jobs = [(len(images), f"{self.prefix}{part_slug(name)}") for name, images in parts]
        loads = [[image] for _, images in parts for image in images]
        framed = iter(self._images(finish_graph(jobs), loads, "part image"))
        return [[next(framed)[0] for _ in images] for _, images in parts]

    def _images(
        self, graph: ImageGraph, images: Sequence[Sequence[Path]], what: str
    ) -> list[list[Path]]:
        nodes = graph.nodes
        for job_nodes, job_images in zip(graph.loads, images, strict=True):
            for node, image in zip(job_nodes, job_images, strict=True):
                nodes = _with_image(nodes, node, self._upload(image))
        outputs = self._run(nodes, graph.weights)
        return [
            output_files(outputs, node, ("images",), what, self.output_root) for node in graph.saves
        ]

    def _run(self, nodes: dict[str, dict], weights: dict[str, tuple[float, str]]) -> dict:
        return run_graph(self.client, nodes, weights, self.report, self.cancelled, **self.knobs)

    def _upload(self, path: Path) -> str:
        if path not in self._uploaded:
            self._uploaded[path] = self.client.upload_image(path)
        return self._uploaded[path]


def run_parts(  # noqa: PLR0913, PLR0917 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    request: PartsRequest,
    image: Path,
    base_body: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> list[list[Path]]:
    check_cancel(cancelled)
    knobs = {"timeout": timeout, "poll_seconds": poll_seconds}
    tools = EngineTools(client, image, base_body, output_root, request.prefix, cancelled, knobs)
    names = [name.strip() for name in request.parts]
    bar = _Bar(report, tools)
    bar.step(0, "Reading the image")
    drawer = Drawer(tools, request.subject, request.known, request.seed)
    drawn = run_tasks(tools, drawer.tasks(names, request.variations), bar.step)
    bar.stretch(_FRAMING_START, 1.0, "Framing the parts")
    results = tools.finish(
        [(name, drawn[part_key(name, index)]) for index, name in enumerate(names)]
    )
    report(1.0, "Done")
    return results


# The parts finish together near the end, so the bar follows the batches instead: each one moves
# it part of the way that is left, and the running graph's progress fills that stretch.
_SHARE = 0.25
_FRAMING_START = 0.95


class _Bar:
    def __init__(self, report: Report, tools: EngineTools) -> None:
        self.report = report
        self.tools = tools

    def step(self, batches: int, message: str) -> None:
        left = 1 - _SHARE
        self.stretch(
            _FRAMING_START * (1 - left**batches),
            _FRAMING_START * (1 - left ** (batches + 1)),
            message,
        )

    def stretch(self, start: float, end: float, message: str) -> None:
        self.report(start, message)

        def inside(fraction: float, _: str) -> None:
            self.report(start + (end - start) * fraction, message)

        self.tools.report = inside


def run_suggest(  # noqa: PLR0913 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    graph: SuggestGraph,
    image: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 300.0,
    poll_seconds: float = 1.0,
) -> Suggestion:
    check_cancel(cancelled)
    report(0.0, "Uploading the image")
    nodes = filled(graph.nodes, "LoadImage", "image", client.upload_image(image))
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return parse_suggestion(text_output(outputs, graph.text_node))


def _with_image(nodes: dict[str, dict], node_id: str, name: str) -> dict[str, dict]:
    node = nodes[node_id]
    return nodes | {node_id: {**node, "inputs": {**node["inputs"], "image": name}}}
