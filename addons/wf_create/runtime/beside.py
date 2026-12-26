# A Blender that does steps of the retopology one after the other, beside the ones shown on the bar.
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Self

from .programs import GeometryWorker
from .retopology_part import PartRun


class Beside:
    def __init__(self, run: PartRun, worker: GeometryWorker) -> None:
        self._cancelled = run.cancelled
        # Tells the steps that nobody waits for them any more.
        self._failed = threading.Event()
        self.run = replace(run, worker=worker, cancelled=self._unwanted)

    def __enter__(self) -> Self:
        self._pool = ThreadPoolExecutor(1)
        return self

    def __exit__(self, failure: type[BaseException] | None, *_: object) -> None:
        if failure is not None:
            self._failed.set()
        self._pool.shutdown()

    def later(self, step: str, quads: int, *arguments: str) -> Future[None]:
        return self._pool.submit(self.run.step, step, quads, *arguments)

    def _unwanted(self) -> bool:
        return self._failed.is_set() or self._cancelled()
