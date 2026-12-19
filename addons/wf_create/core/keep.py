# What the project keeps and what goes to the temporary folder. Beside the .blend stay the meshes
# in a scene, the chosen image of each part, the pasted images and the textures; everything else
# the engine made waits in a temporary folder for a week and is then deleted.
import re
from collections.abc import Collection, Iterable
from pathlib import Path

REFERENCE_DIRECTORY = "references"
MAX_AGE_DAYS = 7
DAY_SECONDS = 24 * 60 * 60
_FALLBACK = "Image"
_UNSAFE = re.compile(r"[^A-Za-z0-9-]+")


def expired(modified: float, now: float, days: int = MAX_AGE_DAYS) -> bool:
    return now - modified > days * DAY_SECONDS


def kept_name(stem: str, suffix: str, taken: Collection[str]) -> str:
    # Windows names are case blind, so a taken name blocks every spelling of it.
    safe = _UNSAFE.sub("_", stem).strip("_") or _FALLBACK
    lowered = {name.lower() for name in taken}
    name, count = f"{safe}{suffix}", 1
    while name.lower() in lowered:
        count += 1
        name = f"{safe}_{count}{suffix}"
    return name


def is_inside(path: Path, folder: Path) -> bool:
    return path.is_relative_to(folder)


def made_textures(folder_name: str, file_names: Iterable[str]) -> bool:
    # A textures folder the add-on wrote holds only its own maps; anything else is the user's.
    names = list(file_names)
    prefix = f"T_{folder_name}_"
    return bool(names) and all(name.startswith(prefix) and name.endswith(".png") for name in names)
