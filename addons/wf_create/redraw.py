# Keeps the panel and the canvas cards fresh while a job or the background downloads run:
# a timer tags the 3D viewport sidebar and the node editor, whose header holds Play and Pause.
import bpy

from . import state

INTERVAL_SECONDS = 1.0
_REGIONS = {"VIEW_3D": {"UI"}, "NODE_EDITOR": {"WINDOW", "HEADER"}}


def _windows() -> list[bpy.types.Window]:
    return list(bpy.context.window_manager.windows)


def redraw_all() -> None:
    for window in _windows():
        if window.screen is None:
            continue
        for area in window.screen.areas:
            wanted = _REGIONS.get(area.type)
            if wanted is None:
                continue
            for region in area.regions:
                if region.type in wanted:
                    region.tag_redraw()


def tick() -> float:
    if state.job_running() or state.background_alive():
        redraw_all()
    return INTERVAL_SECONDS


def register() -> None:
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=INTERVAL_SECONDS, persistent=True)


def unregister() -> None:
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
