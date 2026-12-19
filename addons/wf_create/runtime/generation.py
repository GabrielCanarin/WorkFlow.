# Runs the mesh and texture graphs on the engine: upload, queue, follow progress over the WebSocket
# (or history polling when it drops), honour cancel, and return the saved files. A refined mesh
# runs two graphs, freeing the engine's memory between them.
import contextlib
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ..core.graphs import Graph
from ..core.refine import RefineGraph, Refiner, parse_verdict
from ..core.texture_graph import MapKind, TextureGraph
from .comfy import ComfyClient
from .engine import EngineError
from .files import Cancelled, inside_real_root
from .jobs import Report
from .websocket import ProgressSocket

OUT_OF_MEMORY = "Out of video memory. Close other GPU apps and try again."
_SLICE_SECONDS = 0.25
_SOCKET_CONNECT_SECONDS = 5.0
# Share of the progress bar for Pixal3D and the judge when a refiner follows.
_FIRST_GRAPH_SHARE = 0.4


class GenerationError(RuntimeError):
    pass


class GenerationCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


@dataclass(frozen=True)
class MeshResult:
    glb: Path
    crop: Path
    refiner: Refiner | None = None
    warning: str | None = None
    # The mesh before refining, kept to fall back on if the refiner tore it.
    unrefined: Path | None = None


@dataclass(frozen=True)
class TextureResult:
    glb: Path | None
    maps: dict[MapKind, Path]


@dataclass(frozen=True)
class Shaped:
    # A mesh shaped for refining, kept on its card so a pause between the two loses neither.
    glb: Path
    crop: Path
    refiner: Refiner
    # What the refiner starts from; None when the engine saved no raw mesh for Hi3D.
    source: Path | None
    # The simplified clean mesh, kept if refining fails or tears.
    fallback: Path


def run_mesh(  # noqa: PLR0913, PLR0917 - the plan's interface plus keyword-only knobs
    client: ComfyClient,
    graph: Graph,
    image: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    refine_with: Callable[[Refiner], RefineGraph] | None = None,
    views: Sequence[Path] = (),
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> MeshResult:
    knobs = {"timeout": timeout, "poll_seconds": poll_seconds}
    first_report = report if refine_with is None else _scaled(report, 0.0, _FIRST_GRAPH_SHARE)
    outputs, uploaded = _shape(client, graph, image, views, first_report, cancelled, **knobs)
    if refine_with is None:
        return _result(outputs, graph, output_root)
    shaped = _shaped(outputs, graph, output_root)
    return _refined(
        client,
        refine_with(shaped.refiner),
        uploaded,
        shaped,
        output_root,
        _scaled(report, _FIRST_GRAPH_SHARE, 1.0),
        cancelled,
        free=True,
        **knobs,
    )


def shape_mesh(  # noqa: PLR0913, PLR0917 - the plan's interface plus keyword-only knobs
    client: ComfyClient,
    graph: Graph,
    image: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    views: Sequence[Path] = (),
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> Shaped:
    outputs, _ = _shape(
        client, graph, image, views, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return _shaped(outputs, graph, output_root)


def refine_mesh(  # noqa: PLR0913, PLR0917 - the plan's interface plus keyword-only knobs
    client: ComfyClient,
    graph: RefineGraph,
    image: Path,
    shaped: Shaped,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    free: bool,
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> MeshResult:
    check_cancel(cancelled)
    uploaded = client.upload_image(image) if shaped.source is not None else ""
    return _refined(
        client,
        graph,
        uploaded,
        shaped,
        output_root,
        report,
        cancelled,
        free=free,
        timeout=timeout,
        poll_seconds=poll_seconds,
    )


def _shape(  # noqa: PLR0913, PLR0917 - one graph run's context plus keyword-only knobs
    client: ComfyClient,
    graph: Graph,
    image: Path,
    views: Sequence[Path],
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float,
    poll_seconds: float,
) -> tuple[dict, str]:
    # The image is the pose view, which the refiner also reads; views follow it in the loads.
    images = (image, *views)
    if len(images) != len(graph.loads):
        raise GenerationError(f"The mesh graph takes {len(graph.loads)} images, got {len(images)}.")
    check_cancel(cancelled)
    report(0.0, "Uploading the image")
    # Uploads overwrite by name, so views that share a file name get one each.
    names = [
        client.upload_image(path, f"view{index}_{path.name}" if index else None)
        for index, path in enumerate(images)
    ]
    nodes = graph.nodes
    for load, name in zip(graph.loads, names, strict=True):
        nodes = {**nodes, load: {**nodes[load], "inputs": {**nodes[load]["inputs"], "image": name}}}
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return outputs, names[0]


def _result(outputs: dict, graph: Graph, output_root: Path) -> MeshResult:
    return MeshResult(
        glb=output_file(outputs, graph.mesh_node, ("3d", "images"), "mesh", output_root),
        crop=output_file(outputs, graph.crop_node, ("images",), "crop", output_root),
    )


def _shaped(outputs: dict, graph: Graph, output_root: Path) -> Shaped:
    result = _result(outputs, graph, output_root)
    refiner = _verdict(outputs, graph.judge_node)
    fallback = result.glb
    if graph.fallback_node is not None:
        fallback = output_file(
            outputs, graph.fallback_node, ("3d",), "simplified mesh", output_root
        )
    source = result.glb
    if refiner is Refiner.HI3D and graph.coarse_node is not None:
        try:
            source = output_file(outputs, graph.coarse_node, ("3d",), "raw mesh", output_root)
        except GenerationError:
            source = None
    return Shaped(result.glb, result.crop, refiner, source, fallback)


def _refined(  # noqa: PLR0913, PLR0917 - one refine's context plus keyword-only knobs
    client: ComfyClient,
    graph: RefineGraph,
    uploaded: str,
    shaped: Shaped,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    free: bool,
    timeout: float,
    poll_seconds: float,
) -> MeshResult:
    kept = MeshResult(glb=shaped.fallback, crop=shaped.crop)
    label = shaped.refiner.label
    try:
        if shaped.source is None:
            raise GenerationError("The engine saved no raw mesh to refine.")
        if free:
            client.free()
        refined = _refine(
            client,
            graph,
            uploaded,
            shaped.source,
            output_root,
            report,
            cancelled,
            timeout=timeout,
            poll_seconds=poll_seconds,
        )
    except (GenerationError, EngineError) as error:
        # The clean mesh is already made; a failed refiner should not cost the user the whole run.
        return replace(
            kept, warning=f"Refining with {label} failed, kept the unrefined mesh: {error}"
        )
    return replace(kept, glb=refined, refiner=shaped.refiner, unrefined=shaped.fallback)


def _refine(  # noqa: PLR0913, PLR0917 - one refine run's context plus two keyword-only knobs
    client: ComfyClient,
    graph: RefineGraph,
    image: str,
    mesh: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float,
    poll_seconds: float,
) -> Path:
    check_cancel(cancelled)
    report(0.0, "Uploading the mesh")
    nodes = filled(graph.nodes, "LoadImage", "image", image)
    # Load3D's result is cached by file name, and every run saves coarse_00001_.glb: one name
    # gave the first part's mesh to every refine of a Play run (real PC run).
    name = f"{mesh.parent.name}_{mesh.name}"
    nodes = filled(nodes, "Load3DAdvanced", "model_file", client.upload_model(mesh, name))
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return output_file(outputs, graph.mesh_node, ("3d", "images"), "refined mesh", output_root)


def _verdict(outputs: dict, judge_node: str | None) -> Refiner:
    return parse_verdict(text_output(outputs, judge_node))


def _scaled(report: Report, start: float, end: float) -> Report:
    def scaled(fraction: float, message: str) -> None:
        report(start + (end - start) * fraction, message)

    return scaled


def run_texture(  # noqa: PLR0913, PLR0917 - the plan's interface plus two keyword-only knobs for tests
    client: ComfyClient,
    graph: TextureGraph,
    mesh: Path,
    image: Path | None,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 1800.0,
    poll_seconds: float = 1.0,
) -> TextureResult:
    check_cancel(cancelled)
    report(0.0, "Uploading the mesh")
    nodes = filled(graph.nodes, "Load3DAdvanced", "model_file", client.upload_model(mesh))
    if any(node["class_type"] == "LoadImage" for node in nodes.values()):
        if image is None:
            raise GenerationError("Painting needs the mesh's source image.")
        check_cancel(cancelled)
        report(0.0, "Uploading the image")
        nodes = filled(nodes, "LoadImage", "image", client.upload_image(image))
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    maps = {
        kind: output_file(outputs, node, ("images",), f"{kind.value.lower()} map", output_root)
        for kind, node in graph.map_nodes.items()
    }
    glb = None
    if graph.mesh_node is not None:
        glb = output_file(outputs, graph.mesh_node, ("3d", "images"), "unwrapped mesh", output_root)
    return TextureResult(glb=glb, maps=maps)


def text_output(outputs: dict, node: str | None) -> str | None:
    text = (outputs.get(node) or {}).get("text") if node is not None else None
    if isinstance(text, list):
        text = text[0] if text else None
    return text if isinstance(text, str) else None


def run_graph(  # noqa: PLR0913 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    nodes: dict[str, dict],
    weights: dict[str, tuple[float, str]],
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float,
    poll_seconds: float,
) -> dict:
    deadline = time.monotonic() + timeout
    client_id = uuid.uuid4().hex
    progress = _open_socket(client.port, client_id)
    try:
        check_cancel(cancelled)
        prompt_id = client.queue(nodes, client_id)
        report(0.0, "Waiting for the engine")
        run = _Run(
            client=client,
            prompt_id=prompt_id,
            cancelled=cancelled,
            deadline=deadline,
            timeout=timeout,
            progress=_Progress(weights, report),
        )
        entry = run.wait(progress, poll_seconds)
    finally:
        if progress is not None:
            progress.close()
    outputs = entry.get("outputs")
    return outputs if isinstance(outputs, dict) else {}


def check_cancel(cancelled: Cancelled) -> None:
    if cancelled():
        raise GenerationCancelled("Generation cancelled.")


def filled(nodes: dict[str, dict], class_type: str, field: str, value: str) -> dict[str, dict]:
    targets = [node_id for node_id, node in nodes.items() if node["class_type"] == class_type]
    if not targets:
        raise ValueError(f"The graph has no {class_type} node to receive the upload.")
    return {
        node_id: {**node, "inputs": {**node["inputs"], field: value}}
        if node_id in targets
        else node
        for node_id, node in nodes.items()
    }


def _open_socket(port: int, client_id: str) -> ProgressSocket | None:
    try:
        return ProgressSocket.connect(port, client_id, _SOCKET_CONNECT_SECONDS)
    except OSError:
        # Progress is a nicety; the run still finishes through history polling.
        return None


class _Progress:
    def __init__(self, weights: dict[str, tuple[float, str]], report: Report) -> None:
        self._weights = weights
        self._report = report
        self._done: set[str] = set()
        self._node: str | None = None
        self._fraction = 0.0
        self._message = ""
        self._last: tuple[float, str] | None = None

    def cached(self, nodes: list[str]) -> None:
        self._done.update(nodes)
        self._send()

    def start(self, node: str) -> None:
        if self._node is not None:
            self._done.add(self._node)
        self._node, self._fraction = node, 0.0
        if node in self._weights:
            self._message = self._weights[node][1]
        self._send()

    def step(self, node: str | None, value: float, maximum: float) -> None:
        if node != self._node or maximum <= 0:
            return
        self._fraction = min(max(value / maximum, 0.0), 1.0)
        self._send()

    def finish(self, node: str | None = None) -> None:
        finished = self._node if node is None else node
        if finished is not None:
            self._done.add(finished)
        self._send()

    def _send(self) -> None:
        if not self._message:
            return
        value = sum(share for node, (share, _) in self._weights.items() if node in self._done)
        if self._node in self._weights and self._node not in self._done:
            value += self._weights[self._node][0] * self._fraction
        value = min(value, 1.0)
        if self._last is not None:
            value = max(value, self._last[0])
        current = (value, self._message)
        if current != self._last:
            self._last = current
            self._report(*current)


class _Run:
    def __init__(  # noqa: PLR0913 - one run's fixed context
        self,
        *,
        client: ComfyClient,
        prompt_id: str,
        cancelled: Cancelled,
        deadline: float,
        timeout: float,
        progress: _Progress,
    ) -> None:
        self._client = client
        self._prompt_id = prompt_id
        self._cancelled = cancelled
        self._deadline = deadline
        self._timeout = timeout
        self._progress = progress

    def wait(self, socket: ProgressSocket | None, poll_seconds: float) -> dict:
        if socket is not None:
            try:
                if self._follow(socket):
                    return self._poll(_SLICE_SECONDS)
            except OSError:
                pass
        return self._poll(poll_seconds)

    def _follow(self, socket: ProgressSocket) -> bool:
        while True:
            self._guard()
            for event in socket.events(_SLICE_SECONDS):
                if self._handle(event):
                    return True

    def _handle(self, event: dict) -> bool:
        kind, data = event.get("type"), event.get("data")
        if not isinstance(data, dict) or data.get("prompt_id", self._prompt_id) != self._prompt_id:
            return False
        match kind:
            case "execution_cached":
                self._progress.cached([str(node) for node in data.get("nodes") or []])
            case "executing" if data.get("node") is None:
                self._progress.finish()
                return True
            case "executing":
                self._progress.start(str(data["node"]))
            case "progress":
                self._progress.step(
                    _node_id(data.get("node")), data.get("value", 0), data.get("max", 0)
                )
            case "executed":
                self._progress.finish(_node_id(data.get("node")))
            case "execution_success":
                self._progress.finish()
                return True
            case "execution_error":
                raise _failure(data)
            case "execution_interrupted":
                self._guard()
                raise GenerationError("The engine run was interrupted.")
        return False

    def _poll(self, interval: float) -> dict:
        while True:
            self._guard()
            entry = self._client.history(self._prompt_id)
            if entry is not None:
                return _checked(entry)
            pause_until = time.monotonic() + interval
            while (remaining := pause_until - time.monotonic()) > 0:
                time.sleep(min(remaining, _SLICE_SECONDS))
                self._guard()

    def _guard(self) -> None:
        if self._cancelled():
            self._interrupt()
            raise GenerationCancelled("Generation cancelled.")
        if time.monotonic() >= self._deadline:
            self._interrupt()
            raise GenerationError(
                f"The engine did not finish within {self._timeout / 60:g} minutes."
            )

    def _interrupt(self) -> None:
        # The run is being abandoned either way; a failed interrupt must not hide why. A prompt
        # still waiting in the queue is not interrupted, so it is deleted from the queue too.
        with contextlib.suppress(EngineError):
            self._client.interrupt(self._prompt_id)
        with contextlib.suppress(EngineError):
            self._client.delete_queued(self._prompt_id)


def _node_id(node: object) -> str | None:
    return None if node is None else str(node)


def _failure(data: dict) -> GenerationError:
    message = str(data.get("exception_message") or "").strip()
    kind = str(data.get("exception_type") or "")
    if "out of memory" in message.lower() or "OutOfMemory" in kind:
        return GenerationError(OUT_OF_MEMORY)
    node_type = data.get("node_type") or "an unknown node"
    return GenerationError(f"The engine failed at {node_type}: {message or kind or 'no message'}")


def _checked(entry: dict) -> dict:
    status = entry.get("status")
    if not isinstance(status, dict) or status.get("status_str") != "error":
        return entry
    for item in status.get("messages") or []:
        if isinstance(item, list | tuple) and len(item) == 2 and isinstance(item[1], dict):
            if item[0] == "execution_error":
                raise _failure(item[1])
            if item[0] == "execution_interrupted":
                raise GenerationError("The engine run was interrupted.")
    raise GenerationError("The engine failed without saying why.")


def output_file(
    outputs: dict, node_id: str, keys: tuple[str, ...], what: str, output_root: Path
) -> Path:
    return output_files(outputs, node_id, keys, what, output_root)[0]


def output_files(
    outputs: dict, node_id: str, keys: tuple[str, ...], what: str, output_root: Path
) -> list[Path]:
    node_output = outputs.get(node_id)
    items = [
        item
        for key in keys
        if isinstance(node_output, dict)
        for item in node_output.get(key) or []
        if isinstance(item, dict) and item.get("filename")
    ]
    if not items:
        raise GenerationError(f"The engine did not save the {what}.")
    real_root = Path(os.path.realpath(output_root))
    return [_saved_path(item, what, output_root, real_root) for item in items]


def _saved_path(item: dict, what: str, output_root: Path, real_root: Path) -> Path:
    filename, subfolder = str(item["filename"]), str(item.get("subfolder") or "")
    path = output_root / subfolder / filename
    if not inside_real_root(path, real_root):
        raise GenerationError(
            f"The engine reported a {what} outside its output folder: {subfolder}/{filename}."
        )
    if not path.is_file():
        raise GenerationError(f"The engine's {what} file is missing: {path}.")
    return path
