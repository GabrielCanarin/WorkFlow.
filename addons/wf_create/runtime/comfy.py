# HTTP client for the private ComfyUI: upload input images and meshes, queue a graph, read its
# history, interrupt or unqueue it, and free its memory between graphs. Every request goes
# through the proxy-free engine opener.
import functools
import itertools
import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import quote

from .engine import LOCAL_OPENER, EngineError

UPLOAD_SUBFOLDER = "wf_create"
# Load3D lists and reads meshes from the engine input's 3d folder.
MODEL_SUBFOLDER = "3d"
_BAD_REQUEST = 400
_UPLOAD_CHUNK = 1024 * 1024


class ComfyClient:
    def __init__(self, port: int, timeout: float = 30.0) -> None:
        self.port = port
        self._timeout = timeout

    def upload_image(self, path: Path, name: str | None = None) -> str:
        return self._upload(path, UPLOAD_SUBFOLDER, name or path.name)

    def upload_model(self, path: Path, name: str | None = None) -> str:
        return self._upload(path, MODEL_SUBFOLDER, name or path.name)

    def _upload(self, path: Path, subfolder: str, name: str) -> str:
        boundary = uuid.uuid4().hex
        fields = {"subfolder": subfolder, "overwrite": "true"}
        head, tail = _multipart_frame(boundary, fields, name)
        content_type = f"multipart/form-data; boundary={boundary}"
        # The file is streamed between the form parts, never held whole in memory.
        with path.open("rb") as file:
            length = len(head) + os.fstat(file.fileno()).st_size + len(tail)
            chunks = iter(functools.partial(file.read, _UPLOAD_CHUNK), b"")
            body = itertools.chain((head,), chunks, (tail,))
            reply = self._json("/upload/image", body, content_type, length=length)
        name, subfolder = reply.get("name"), reply.get("subfolder", "")
        if not isinstance(name, str) or not name:
            raise EngineError(f"The engine did not name the uploaded file: {reply!r}.")
        return f"{subfolder}/{name}" if subfolder else name

    def queue(self, nodes: dict, client_id: str) -> str:
        body = json.dumps({"prompt": nodes, "client_id": client_id}).encode()
        try:
            reply = self._json("/prompt", body, "application/json", refusals=True)
        except _Refused as refusal:
            raise EngineError(_refusal_sentence(refusal.body)) from None
        prompt_id = reply.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise EngineError(f"The engine did not return a prompt id: {reply!r}.")
        return prompt_id

    def history(self, prompt_id: str) -> dict | None:
        reply = self._json(f"/history/{quote(prompt_id, safe='')}")
        entry = reply.get(prompt_id)
        return entry if isinstance(entry, dict) else None

    def interrupt(self, prompt_id: str) -> None:
        self._json("/interrupt", json.dumps({"prompt_id": prompt_id}).encode(), "application/json")

    def free(self) -> None:
        body = json.dumps({"unload_models": True, "free_memory": True}).encode()
        self._json("/free", body, "application/json")

    def delete_queued(self, prompt_id: str) -> None:
        self._json("/queue", json.dumps({"delete": [prompt_id]}).encode(), "application/json")

    def _json(
        self,
        path: str,
        body: bytes | Iterable[bytes] | None = None,
        content_type: str | None = None,
        refusals: bool = False,
        length: int | None = None,
    ) -> dict:
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=body)
        if content_type is not None:
            request.add_header("Content-Type", content_type)
        if length is not None:
            request.add_header("Content-Length", str(length))
        try:
            with LOCAL_OPENER.open(request, timeout=self._timeout) as response:
                data = response.read()
        except urllib.error.HTTPError as error:
            with error:
                if refusals and error.code == _BAD_REQUEST:
                    raise _Refused(error.read()) from error
                raise EngineError(f"The engine answered {error.code} to {path}.") from error
        except (urllib.error.URLError, OSError) as error:
            raise EngineError(f"The engine did not answer {path}: {error}") from error
        try:
            reply = json.loads(data) if data.strip() else {}
        except ValueError as error:
            raise EngineError(f"The engine sent an unreadable answer to {path}.") from error
        if not isinstance(reply, dict):
            raise EngineError(f"The engine sent an unexpected answer to {path}: {reply!r}.")
        return reply


class _Refused(Exception):  # noqa: N818 - internal signal carrying the 400 body
    def __init__(self, body: bytes) -> None:
        super().__init__("refused")
        self.body = body


def _multipart_frame(boundary: str, fields: dict[str, str], filename: str) -> tuple[bytes, bytes]:
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    ]
    kind = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    safe_name = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
        f'filename="{safe_name}"\r\nContent-Type: {kind}\r\n\r\n'
    )
    return "".join(parts).encode(), f"\r\n--{boundary}--\r\n".encode()


def _refusal_sentence(body: bytes) -> str:
    try:
        reply = json.loads(body)
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        return "The engine refused the graph without saying why."
    error = reply.get("error")
    error = error if isinstance(error, dict) else {"message": str(error or "")}
    sentence = f"The engine refused the graph: {error.get('message') or 'invalid graph'}"
    problems = _node_problems(reply.get("node_errors"))
    if problems:
        return f"{sentence}. " + "; ".join(problems) + "."
    if error.get("details"):
        return f"{sentence}: {error['details']}."
    return f"{sentence}."


def _node_problems(node_errors: object) -> list[str]:
    if not isinstance(node_errors, dict):
        return []
    problems: list[str] = []
    for node_id, info in node_errors.items():
        if not isinstance(info, dict):
            continue
        class_type = info.get("class_type", "unknown node")
        for item in info.get("errors", []):
            if not isinstance(item, dict):
                continue
            text = str(item.get("message", "error"))
            if item.get("details"):
                text += f": {item['details']}"
            problems.append(f"Node {node_id} ({class_type}): {text}")
    return problems
