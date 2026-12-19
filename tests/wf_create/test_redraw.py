from types import SimpleNamespace

import bpy

import wf_create
from wf_create import redraw, state


class Region:
    def __init__(self, kind: str) -> None:
        self.type = kind
        self.redraws = 0

    def tag_redraw(self) -> None:
        self.redraws += 1


def window(*areas: tuple[str, list[Region]]):
    screen = SimpleNamespace(areas=[SimpleNamespace(type=kind, regions=r) for kind, r in areas])
    return SimpleNamespace(screen=screen)


def test_the_tick_redraws_only_the_ui_regions_of_the_3d_viewport(monkeypatch):
    ui, tools, other = Region("UI"), Region("TOOLS"), Region("UI")
    windows = [window(("VIEW_3D", [ui, tools]), ("PROPERTIES", [other]))]
    monkeypatch.setattr(redraw, "_windows", lambda: windows)
    monkeypatch.setattr(state, "background", SimpleNamespace(alive=lambda: True))

    interval = redraw.tick()

    assert (ui.redraws, tools.redraws, other.redraws) == (1, 0, 0)
    assert interval == redraw.INTERVAL_SECONDS


def test_the_tick_redraws_while_an_install_job_runs(monkeypatch):
    ui = Region("UI")
    monkeypatch.setattr(redraw, "_windows", lambda: [window(("VIEW_3D", [ui]))])
    monkeypatch.setattr(state, "background", None)
    monkeypatch.setattr(state, "job_running", lambda: True)

    redraw.tick()

    assert ui.redraws == 1


def test_the_tick_leaves_the_screen_alone_when_nothing_downloads(monkeypatch):
    ui = Region("UI")
    monkeypatch.setattr(redraw, "_windows", lambda: [window(("VIEW_3D", [ui]))])
    monkeypatch.setattr(state, "background", None)
    monkeypatch.setattr(state, "job_running", lambda: False)

    redraw.tick()

    assert ui.redraws == 0


def test_the_tick_skips_windows_without_a_screen(monkeypatch):
    monkeypatch.setattr(redraw, "_windows", lambda: [SimpleNamespace(screen=None)])
    monkeypatch.setattr(state, "background", SimpleNamespace(alive=lambda: True))

    redraw.tick()


def test_the_redraw_timer_lives_between_register_and_unregister():
    wf_create.register()
    registered = bpy.app.timers.is_registered(redraw.tick)
    wf_create.unregister()

    assert registered
    assert not bpy.app.timers.is_registered(redraw.tick)


def test_the_tick_redraws_the_canvas_cards_and_its_play_buttons_while_a_job_runs(monkeypatch):
    canvas, header, sidebar = Region("WINDOW"), Region("HEADER"), Region("UI")
    monkeypatch.setattr(
        redraw, "_windows", lambda: [window(("NODE_EDITOR", [canvas, header, sidebar]))]
    )
    monkeypatch.setattr(state, "background", None)
    monkeypatch.setattr(state, "job_running", lambda: True)

    redraw.tick()

    assert (canvas.redraws, header.redraws, sidebar.redraws) == (1, 1, 0)
