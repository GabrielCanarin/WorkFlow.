import os
import time

import bpy
import pytest
from blend_builders import save_image

import wf_create
from wf_create import housekeeping, state
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.keep import DAY_SECONDS
from wf_create.services.part_cards import set_images

pytestmark = pytest.mark.blender


def test_the_handlers_live_between_register_and_unregister():
    wf_create.register()
    hooked = [housekeeping.before_save in bpy.app.handlers.save_pre]
    hooked.append(housekeeping.after_save in bpy.app.handlers.save_post)
    hooked.append(housekeeping.after_load in bpy.app.handlers.load_post)
    timer = bpy.app.timers.is_registered(housekeeping.clean_up)
    wf_create.unregister()

    assert hooked == [True, True, True]
    assert timer
    assert housekeeping.before_save not in bpy.app.handlers.save_pre
    assert not bpy.app.timers.is_registered(housekeeping.clean_up)


def test_saving_keeps_the_chosen_part_image_beside_the_blend(registered, tmp_path):
    bpy.ops.wm.read_homefile(use_empty=True)
    tree = ensure_canvas(bpy.data)
    output = state.engine_paths().output / "wf_create" / "run"
    part = tree.nodes.new("WF_CreateNodePart")
    part.part = "Hat"
    set_images(part, [save_image(output / "hat.png", 4, 4)])
    blend = tmp_path / "project" / "witch.blend"
    blend.parent.mkdir()

    bpy.ops.wm.save_as_mainfile(filepath=str(blend))

    assert part.images[0].path == "//references/Hat.png"
    assert (blend.parent / "references" / "Hat.png").is_file()


def test_old_engine_runs_are_deleted(registered):
    run = state.engine_paths().output / "wf_create" / "old"
    run.mkdir(parents=True)
    stamp = time.time() - 8 * DAY_SECONDS
    os.utime(run, (stamp, stamp))

    housekeeping.clean_up()

    assert not run.exists()
