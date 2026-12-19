# The run's progress bar, drawn at the top middle of the canvas under Play, Next Step and Pause:
# the header has one row only, so the bar is painted over the canvas itself.
import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from ..canvas.cards import TREE_ID
from ..operators.run_flow import progress

_WIDTH = 320
_HEIGHT = 22
_TOP_GAP = 12
_TEXT_SIZE = 12
_handle: object | None = None


Box = tuple[float, float, float, float]
Color = tuple[float, float, float, float]


def _rect(shader: gpu.types.GPUShader, box: Box, color: Color) -> None:
    x, y, w, h = box
    corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    batch = batch_for_shader(shader, "TRIS", {"pos": corners}, indices=((0, 1, 2), (0, 2, 3)))
    shader.uniform_float("color", color)
    batch.draw(shader)


def draw() -> None:
    context = bpy.context
    if getattr(context.space_data, "tree_type", None) != TREE_ID:
        return
    shown = progress()
    if shown is None:
        return
    factor, text = shown
    scale = context.preferences.system.ui_scale
    region = context.region
    width, height = _WIDTH * scale, _HEIGHT * scale
    x = (region.width - width) / 2
    y = region.height - (_TOP_GAP * scale) - height
    # The theme's own progress bar colours, as the header bar had them.
    theme = context.preferences.themes[0].user_interface.wcol_progress
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    _rect(shader, (x, y, width, height), tuple(theme.inner))
    _rect(shader, (x, y, width * factor, height), tuple(theme.item))
    gpu.state.blend_set("NONE")
    label = text or f"{round(factor * 100)}%"
    font = 0
    blf.size(font, _TEXT_SIZE * scale)
    blf.color(font, *theme.text, 1.0)
    text_width, text_height = blf.dimensions(font, label)
    blf.position(font, x + (width - text_width) / 2, y + (height - text_height) / 2, 0)
    blf.draw(font, label)


def register() -> None:
    global _handle  # noqa: PLW0603 - one draw handler for the whole add-on
    _handle = bpy.types.SpaceNodeEditor.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")


def unregister() -> None:
    global _handle  # noqa: PLW0603 - one draw handler for the whole add-on
    if _handle is not None:
        bpy.types.SpaceNodeEditor.draw_handler_remove(_handle, "WINDOW")
        _handle = None
