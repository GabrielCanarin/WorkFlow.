# Deletes what waited in the temporary folders for more than a week, and moves what the project no
# longer needs into one. Files still open elsewhere are left for the next time.
import os
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

from ..core.keep import expired, kept_name


def delete_expired(folders: Iterable[Path]) -> int:
    now = time.time()
    deleted = 0
    for folder in folders:
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            try:
                if not expired(entry.stat().st_mtime, now):
                    continue
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            except OSError:
                continue
            deleted += 1
    return deleted


def move_to_temporary(path: Path, temporary: Path) -> Path:
    temporary.mkdir(parents=True, exist_ok=True)
    taken = {entry.name for entry in temporary.iterdir()}
    target = temporary / kept_name(path.stem, path.suffix, taken)
    shutil.move(path, target)
    # The week starts when it leaves the project, not when it was made.
    os.utime(target)
    return target
