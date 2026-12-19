# Where the engine lives: one fixed per-user folder, so nobody has to choose. Images pasted on the
# canvas and files waiting to be deleted sit beside it, outside the .blend.
from collections.abc import Mapping
from pathlib import Path

_FOLDER = Path("WorkFlow") / "Engine"
_PASTED = "Pasted"
_TEMPORARY = "Temp"


def default_engine_root(windows: bool, env: Mapping[str, str], home: Path) -> Path:
    if windows:
        base = env.get("LOCALAPPDATA") or home / "AppData" / "Local"
    else:
        base = env.get("XDG_DATA_HOME") or home / ".local" / "share"
    return Path(base) / _FOLDER


def pasted_image_path(engine_root: Path, name: str) -> Path:
    return engine_root.parent / _PASTED / f"{name}.png"


def temporary_folder(engine_root: Path) -> Path:
    return engine_root.parent / _TEMPORARY
