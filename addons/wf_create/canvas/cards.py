# The Image, Parts, Part, Views, 3D and Texture cards. Drawing only reads values; the operators
# change them.
import uuid
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .. import state
from ..core.part_prompts import Kind, Subject
from ..core.parts_graph import MAX_VARIATIONS
from ..core.sides import VIEW_ORDER, View
from ..core.text import wrap_lines
from ..core.texture_graph import TEXTURE_SIZES, MapKind
from .sockets import WF_CreateSocketImage, WF_CreateSocketMesh, WF_CreateSocketParts

TREE_ID = "WF_CreateTree"
GENERATE_ID = "wf_create.generate"
GENERATE_TEXTURE_ID = "wf_create.generate_texture"
CANCEL_ID = "wf_create.cancel_generation"
LOAD_IMAGE_ID = "wf_create.load_image"
PASTE_IMAGE_ID = "wf_create.paste_image"
SELECT_MESH_ID = "wf_create.select_mesh"
SUGGEST_PARTS_ID = "wf_create.suggest_parts"
ADD_PART_ID = "wf_create.add_part"
REMOVE_PART_ID = "wf_create.remove_part"
GENERATE_PARTS_ID = "wf_create.generate_parts"
CHOOSE_PART_IMAGE_ID = "wf_create.choose_part_image"
REDO_PART_ID = "wf_create.redo_part"
OPEN_PART_IMAGE_ID = "wf_create.open_part_image"
GENERATE_VIEWS_ID = "wf_create.generate_views"
CLEAR_VIEW_ID = "wf_create.clear_view"
# Template icons are sized in units of about 20 px: the chosen variation fills the card width and
# the strip fits four small ones per row.
_PREVIEW_UNIT = 22.0
_STRIP_UNIT = 30.0
_STRIP_SCALE = 3.0
_STRIP_COLUMNS = 4
_BLANK_ICON = (
    bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items["BLANK1"].value
)

# Thumbnails of the card images, like a keymap list: created in register, freed in unregister.
_previews: bpy.utils.previews.ImagePreviewCollection | None = None


def open_previews() -> None:
    global _previews  # noqa: PLW0603 - the preview collection lives between register and unregister
    if _previews is None:
        _previews = bpy.utils.previews.new()


def close_previews() -> None:
    global _previews  # noqa: PLW0603 - the preview collection lives between register and unregister
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
    _previews = None


def thumbnail(path: str) -> int:
    # 0 when the file is missing; a loaded preview skips the file check on later redraws.
    if _previews is None or not path:
        return 0
    path = bpy.path.abspath(path)
    if path not in _previews:
        if not Path(path).is_file():
            return 0
        _previews.load(path, path, "IMAGE")
    return _previews[path].icon_id


def image_source(node: bpy.types.Node) -> Path:
    if isinstance(node, WF_CreateNodeViews):
        source = view_source(node)
        if source is None:
            raise ValueError("Connect an Image card (or a Part card) to the Views card.")
        return image_source(source)
    if isinstance(node, WF_CreateNodePart):
        chosen = node.chosen_path()
        if not chosen:
            raise ValueError(f"Generate the {node.part or 'part'} on its Part card first.")
        return Path(chosen)
    if not node.image_path:
        raise ValueError("Load an image file on the Image card.")
    return Path(bpy.path.abspath(node.image_path))


def removes_background(node: bpy.types.Node) -> bool:
    # Part images are drawn on white, so their background always has to go.
    if isinstance(node, WF_CreateNodeViews):
        source = view_source(node)
        return True if source is None else removes_background(source)
    return node.remove_background if isinstance(node, WF_CreateNodeImage) else True


def _preview_path(node: bpy.types.Node) -> str:
    return bpy.path.abspath(node.image_path) if node.image_path else ""


def _operator(
    layout: bpy.types.UILayout,
    idname: str,
    text: str,
    icon: str,
    depress: bool = False,
    **values: object,
) -> None:
    properties = layout.operator(idname, text=text, icon=icon, depress=depress)
    # Blender draws an operator that is not registered as a disabled button and returns None.
    if properties is None:
        return
    for name, value in values.items():
        setattr(properties, name, value)


class CanvasCard:
    # (socket type, name) of the card's sockets, top to bottom; the wiring menu reads them too.
    INPUTS: tuple[tuple[str, str], ...] = ()
    OUTPUTS: tuple[tuple[str, str], ...] = ()

    @classmethod
    def poll(cls, tree: bpy.types.NodeTree) -> bool:
        return tree.bl_idname == TREE_ID

    def add_sockets(self) -> None:
        for kind, name in self.INPUTS:
            self.inputs.new(kind, name)
        for kind, name in self.OUTPUTS:
            self.outputs.new(kind, name)


class RunningCard(CanvasCard):
    run_token: StringProperty(
        name="Run token",
        description="Names the run this card started; empty when none is running",
        default="",
    )
    error: StringProperty(name="Error", description="Why the last run failed", default="")

    def running_here(self) -> bool:
        job = state.job.snapshot() if state.job is not None else None
        return (
            job is not None and job.running and bool(self.run_token) and job.tag == self.run_token
        )

    def draw_run(
        self,
        layout: bpy.types.UILayout,
        generate_id: str,
        blocked: str | None = None,
        text: str = "Generate",
    ) -> None:
        job = state.job.snapshot() if state.job is not None else None
        if self.running_here():
            layout.progress(factor=job.progress, type="BAR", text=job.message)
            _operator(
                layout,
                CANCEL_ID,
                "Cancel",
                "CANCEL",
                tree_name=self.id_data.name,
                node_name=self.name,
            )
        else:
            column = layout.column()
            column.scale_y = 1.4
            column.enabled = (job is None or not job.running) and blocked is None
            _operator(
                column,
                generate_id,
                text,
                "PLAY",
                tree_name=self.id_data.name,
                node_name=self.name,
            )
        if self.error:
            _message(layout, self.error, "ERROR", self.width)


class WF_CreateNodeImage(CanvasCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeImage"
    bl_label = "Image"
    bl_icon = "IMAGE_DATA"
    bl_width_default = 260
    OUTPUTS = ((WF_CreateSocketImage.bl_idname, "Image"),)

    image_path: StringProperty(
        name="Image",
        description="Image file to turn into a 3D model",
        default="",
        subtype="FILE_PATH",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    remove_background: BoolProperty(
        name="Remove background",
        description="Cut the subject out first; skipped when the image already has transparency",
        default=True,
    )

    def init(self, context: bpy.types.Context) -> None:
        self.add_sockets()

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        names = {"tree_name": self.id_data.name, "node_name": self.name}
        path = _preview_path(self)
        _picture(layout.box(), path, self.width / _PREVIEW_UNIT)
        row = layout.row(align=True)
        _operator(row, LOAD_IMAGE_ID, "", "FILEBROWSER", **names)
        _operator(row, PASTE_IMAGE_ID, "", "PASTEDOWN", **names)
        layout.prop(self, "remove_background")


def _row_edited(item: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    item.suggested = False


class WF_CREATE_PG_part(bpy.types.PropertyGroup):
    name: StringProperty(
        name="Part",
        description="The part to draw alone, in English (for example body, head, hair, wheel)",
        default="",
        update=_row_edited,
    )
    use: BoolProperty(name="Use", description="Generate this part", default=True)
    card: StringProperty(
        name="Part card", description="Id of the Part card this row fills", default=""
    )
    suggested: BoolProperty(
        name="Suggested",
        description="The AI wrote this row and nobody changed it; Suggest Parts may replace it",
        default=False,
    )


class WF_CREATE_PG_part_image(bpy.types.PropertyGroup):
    path: StringProperty(
        name="Image", default="", subtype="FILE_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"}
    )


class WF_CreateNodeParts(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeParts"
    bl_label = "Parts"
    bl_icon = "MOD_EXPLODE"
    bl_width_default = 340
    INPUTS = ((WF_CreateSocketImage.bl_idname, "Image"),)
    OUTPUTS = ((WF_CreateSocketParts.bl_idname, "Parts"),)

    items: CollectionProperty(type=WF_CREATE_PG_part)
    subject: StringProperty(
        name="Subject",
        description="What the image shows, as Suggest Parts read it (for example witch, car)",
        default="",
    )
    subject_kind: StringProperty(
        name="Subject kind",
        description="PERSON, CREATURE or OBJECT, as Suggest Parts read it",
        default="",
    )
    variations: IntProperty(
        name="Variations",
        description="How many versions of each part the AI draws for you to choose from",
        default=2,
        min=1,
        max=MAX_VARIATIONS,
    )

    def init(self, context: bpy.types.Context) -> None:
        self.add_sockets()

    def copy(self, node: bpy.types.Node) -> None:
        # A duplicated Parts card makes Part cards of its own instead of taking over these.
        for item in self.items:
            item.card = ""
        self.run_token = ""

    def add_part(self, name: str = "") -> bpy.types.PropertyGroup:
        item = self.items.add()
        item.name = name
        return item

    def described(self) -> Subject | None:
        try:
            kind = Kind(self.subject_kind)
        except ValueError:
            return None
        return Subject(self.subject.strip() or kind.value.lower(), kind)

    def chosen_rows(self) -> list[int]:
        return [index for index, item in enumerate(self.items) if item.use and item.name.strip()]

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        busy = state.job_running()
        names = {"tree_name": self.id_data.name, "node_name": self.name}
        source = upstream_image(self)
        row = layout.row()
        row.enabled = source is not None and not busy
        _operator(
            row,
            SUGGEST_PARTS_ID,
            "Suggest Parts Again" if len(self.items) else "Suggest Parts",
            "LIGHT",
            **names,
        )
        if self.subject_kind:
            # What the AI read the image as; a wrong word ("demon" for a masked boy) leads every
            # prompt astray, so the user can correct it.
            layout.prop(self, "subject", text="Is")
        column = layout.column(align=True)
        for index, item in enumerate(self.items):
            self._draw_row(column, index, item, busy or source is None, names)
        _operator(layout, ADD_PART_ID, "Add Part", "ADD", **names)
        layout.prop(self, "variations")
        count = len(self.chosen_rows())
        blocked = "Connect an Image card." if source is None else None
        if blocked is None and not count:
            blocked = "Add or tick at least one part."
        text = f"Generate {count} Part{'s' if count != 1 else ''}" if count else "Generate Parts"
        self.draw_run(layout, GENERATE_PARTS_ID, blocked, text)

    def _draw_row(
        self,
        layout: bpy.types.UILayout,
        index: int,
        item: bpy.types.PropertyGroup,
        locked: bool,
        names: dict[str, str],
    ) -> None:
        line = layout.row(align=True)
        line.prop(item, "use", text="")
        name = line.row(align=True)
        name.active = item.use
        name.prop(item, "name", text="")
        one = line.row(align=True)
        one.enabled = not locked and bool(item.name.strip())
        _indexed(one, GENERATE_PARTS_ID, "", "PLAY", index, **names)
        remove = line.row(align=True)
        remove.enabled = not self.running_here()
        _indexed(remove, REMOVE_PART_ID, "", "X", index, **names)


class WF_CreateNodePart(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodePart"
    bl_label = "Part"
    bl_icon = "IMAGE_PLANE"
    bl_width_default = 320
    INPUTS = ((WF_CreateSocketParts.bl_idname, "Parts"),)
    OUTPUTS = ((WF_CreateSocketImage.bl_idname, "Image"),)

    part: StringProperty(name="Part", description="The part these images show", default="")
    uid: StringProperty(
        name="Id", description="Names this card for its Parts row, whatever its label", default=""
    )
    images: CollectionProperty(type=WF_CREATE_PG_part_image)
    chosen: IntProperty(
        name="Chosen", description="The variation sent on to the next card", default=0, min=0
    )

    def init(self, context: bpy.types.Context) -> None:
        self.uid = uuid.uuid4().hex
        self.add_sockets()

    def copy(self, node: bpy.types.Node) -> None:
        self.uid = uuid.uuid4().hex
        self.run_token = ""

    def draw_label(self) -> str:
        return self.part or "Part"

    def chosen_path(self) -> str:
        # Kept images are stored relative to the .blend.
        if 0 <= self.chosen < len(self.images):
            return bpy.path.abspath(self.images[self.chosen].path)
        return ""

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        names = {"tree_name": self.id_data.name, "node_name": self.name}
        if not len(self.images):
            self.draw_run(layout, REDO_PART_ID, part_blocked(self), "Generate")
            return
        _image(layout.box(), self.chosen_path(), self.width / _PREVIEW_UNIT)
        self._draw_strip(layout, names)
        actions = layout.row(align=True)
        redo = actions.row(align=True)
        redo.enabled = not state.job_running()
        _indexed(redo, REDO_PART_ID, "Redo This One", "FILE_REFRESH", self.chosen, **names)
        _indexed(actions, OPEN_PART_IMAGE_ID, "", "FULLSCREEN_ENTER", self.chosen, **names)
        more = actions.row(align=True)
        more.enabled = redo.enabled and len(self.images) < MAX_VARIATIONS
        _indexed(more, REDO_PART_ID, "", "ADD", len(self.images), **names)
        self.draw_run(layout, REDO_PART_ID, part_blocked(self), "Redo All")

    def _draw_strip(self, layout: bpy.types.UILayout, names: dict[str, str]) -> None:
        # Small numbered thumbnails under the big one; clicking a number chooses that variation.
        columns = min(len(self.images), _STRIP_COLUMNS)
        grid = layout.grid_flow(row_major=True, columns=columns, even_columns=True, align=True)
        scale = min(_STRIP_SCALE, self.width / (_STRIP_UNIT * columns))
        for index, item in enumerate(self.images):
            column = grid.column(align=True)
            _image(column, item.path, scale)
            chosen = index == self.chosen
            _operator(
                column, CHOOSE_PART_IMAGE_ID, str(index + 1), "NONE", chosen, index=index, **names
            )


class WF_CREATE_PG_view(bpy.types.PropertyGroup):
    side: StringProperty(name="Side", description="The side of the object this view shows")
    use: BoolProperty(
        name="Use",
        description="Generate this view and send it with your image to the 3D card",
        default=False,
    )
    path: StringProperty(name="Image", default="", subtype="FILE_PATH")
    made_from: StringProperty(
        name="Made From",
        description="The side and image this view was drawn from; another one makes it out of date",
        default="",
    )


class WF_CreateNodeViews(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeViews"
    bl_label = "Views"
    bl_icon = "CAMERA_DATA"
    bl_width_default = 340
    INPUTS = ((WF_CreateSocketImage.bl_idname, "Image"),)
    OUTPUTS = ((WF_CreateSocketImage.bl_idname, "Views"),)

    reference: EnumProperty(
        name="Your Image",
        description="The side of the object your image shows",
        items=tuple(
            (view.value, view.label, f"Your image shows the object's {view.label.lower()}")
            for view in VIEW_ORDER
        ),
        default=View.FRONT.value,
    )
    views: CollectionProperty(type=WF_CREATE_PG_view)

    def init(self, context: bpy.types.Context) -> None:
        self.add_sockets()
        for view in VIEW_ORDER:
            item = self.views.add()
            item.side = view.value

    def copy(self, node: bpy.types.Node) -> None:
        self.run_token = ""

    def slot(self, view: View) -> bpy.types.PropertyGroup:
        return next(item for item in self.views if item.side == view.value)

    def wanted(self) -> list[View]:
        reference = View(self.reference)
        return [view for view in VIEW_ORDER if view is not reference and self.slot(view).use]

    def stamp(self) -> str:
        # A view is drawn from one side of one image; the 3D card skips it once either changes.
        return f"{self.reference}|{_source_path(view_source(self))}"

    def ready_views(self) -> list[tuple[View, str]]:
        # The ticked, up to date views that have an image, besides the user's image. Views wait in
        # the temporary folder, so an old one may be gone.
        stamp = self.stamp()
        slots = ((view, self.slot(view)) for view in self.wanted())
        return [
            (view, slot.path)
            for view, slot in slots
            if slot.path and slot.made_from == stamp and Path(slot.path).is_file()
        ]

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        names = {"tree_name": self.id_data.name, "node_name": self.name}
        source = view_source(self)
        layout.row().prop(self, "reference", expand=True)
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        scale = self.width / (_STRIP_UNIT * 2)
        for index, view in enumerate(VIEW_ORDER):
            self._draw_view(grid.box(), index, view, source, scale, names)
        count = len(self.wanted())
        blocked = "Connect an Image card." if source is None else None
        if blocked is None and not count:
            blocked = "Tick at least one view to generate."
        text = f"Generate {count} View{'s' if count != 1 else ''}" if count else "Generate Views"
        self.draw_run(layout, GENERATE_VIEWS_ID, blocked, text)

    def _draw_view(  # noqa: PLR0913, PLR0917 - one cell of the grid and what it shows
        self,
        layout: bpy.types.UILayout,
        index: int,
        view: View,
        source: bpy.types.Node | None,
        scale: float,
        names: dict[str, str],
    ) -> None:
        # Every cell has a header, a picture area and a button row, so the four line up.
        if view.value == self.reference:
            layout.label(text=view.label, icon="IMAGE_DATA")
            _picture(layout, _source_path(source), scale)
            layout.label(text="")
            return
        item = self.slot(view)
        old = item.path and item.made_from != self.stamp()
        layout.prop(item, "use", text=f"{view.label} (out of date)" if old else view.label)
        picture = layout.column(align=True)
        picture.active = item.use
        _picture(picture, item.path, scale)
        actions = layout.row(align=True)
        redo = actions.row(align=True)
        redo.enabled = source is not None and not state.job_running()
        if not item.path:
            _indexed(redo, GENERATE_VIEWS_ID, "Generate", "PLAY", index, **names)
            return
        _indexed(redo, GENERATE_VIEWS_ID, "Redo", "FILE_REFRESH", index, **names)
        _indexed(actions, CLEAR_VIEW_ID, "", "X", index, **names)


def _picture(layout: bpy.types.UILayout, path: str, scale: float) -> None:
    # An empty square of the same size stands in until the view is drawn.
    if path and thumbnail(path):
        _image(layout, path, scale)
    else:
        layout.template_icon(icon_value=_BLANK_ICON, scale=scale)


def _source_path(source: bpy.types.Node | None) -> str:
    if source is None:
        return ""
    try:
        return str(image_source(source))
    except ValueError:
        return ""


def view_source(card: WF_CreateNodeViews) -> bpy.types.Node | None:
    # The Image or Part card that holds the user's image.
    return upstream(card, WF_CreateNodeImage) or upstream(card, WF_CreateNodePart)


def _message(layout: bpy.types.UILayout, text: str, icon: str, width: float) -> None:
    column = layout.column(align=True)
    for index, line in enumerate(wrap_lines(text, width)):
        column.label(text=line, icon=icon if index == 0 else "BLANK1")


def _draw_select(layout: bpy.types.UILayout, card: bpy.types.Node) -> None:
    # Selects and frames the card's mesh in the 3D view.
    row = layout.row()
    row.alignment = "RIGHT"
    _operator(
        row,
        SELECT_MESH_ID,
        "",
        "RESTRICT_SELECT_OFF",
        tree_name=card.id_data.name,
        node_name=card.name,
    )


def _image(layout: bpy.types.UILayout, path: str, scale: float) -> None:
    icon = thumbnail(path)
    if icon:
        layout.template_icon(icon_value=icon, scale=scale)
    else:
        layout.label(text="Missing file", icon="ERROR")


class WF_CREATE_PG_shaped(bpy.types.PropertyGroup):
    # A mesh shaped and waiting for its refine, while Play shapes every 3D card first.
    glb: StringProperty(name="Mesh", default="", subtype="FILE_PATH")
    crop: StringProperty(name="Crop", default="", subtype="FILE_PATH")
    refiner: StringProperty(name="Refiner", default="")
    source: StringProperty(name="Refine From", default="", subtype="FILE_PATH")
    fallback: StringProperty(name="Fallback", default="", subtype="FILE_PATH")


class WF_CreateNodeMesh(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeMesh"
    bl_label = "3D"
    bl_icon = "MESH_MONKEY"
    bl_width_default = 240
    INPUTS = ((WF_CreateSocketImage.bl_idname, "Image"),)
    OUTPUTS = ((WF_CreateSocketMesh.bl_idname, "Mesh"),)

    refine: BoolProperty(
        name="Refine",
        description="Add fine detail with Hi3D or Direct3D, chosen for the object by the AI",
        default=True,
    )
    final_faces: IntProperty(
        name="Final faces",
        description="Face count of the generated mesh",
        default=30_000,
        min=5_000,
        max=300_000,
        step=1_000,
    )
    target_height: FloatProperty(
        name="Height (m)",
        description="Real height of the generated mesh, standing on the ground at the 3D cursor",
        default=1.0,
        min=0.01,
        soft_max=20.0,
        subtype="DISTANCE",
        unit="LENGTH",
    )

    shaped: PointerProperty(type=WF_CREATE_PG_shaped)
    last_mesh: PointerProperty(
        name="Last Mesh",
        description="The newest mesh this card made, which the Texture card paints",
        type=bpy.types.Object,
    )

    def init(self, context: bpy.types.Context) -> None:
        self.add_sockets()

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        layout.prop(self, "refine")
        if not self.refine:
            layout.prop(self, "final_faces")
        layout.prop(self, "target_height")
        obj = self.last_mesh
        if obj is not None and obj.users_scene:
            _draw_select(layout, self)
        self.draw_run(layout, GENERATE_ID)


class WF_CreateNodeTexture(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeTexture"
    bl_label = "Texture"
    bl_icon = "TEXTURE"
    bl_width_default = 240
    INPUTS = ((WF_CreateSocketMesh.bl_idname, "Mesh"),)

    size: EnumProperty(
        name="Size",
        description="Width and height of each texture map, in pixels",
        items=tuple(
            (str(size), f"{size // 1024}K", f"{size} x {size} pixels") for size in TEXTURE_SIZES
        ),
        default="2048",
    )
    map_color: BoolProperty(name="Color", description="Paint the base color", default=True)
    map_metal: BoolProperty(name="Metal", description="Paint where it is metal", default=True)
    map_roughness: BoolProperty(
        name="Roughness", description="Paint how rough or shiny it is", default=True
    )
    map_ao: BoolProperty(
        name="AO", description="Bake ambient occlusion from the mesh shape", default=True
    )

    def init(self, context: bpy.types.Context) -> None:
        self.add_sockets()

    def maps(self) -> frozenset[MapKind]:
        ticked = {
            MapKind.COLOR: self.map_color,
            MapKind.METAL: self.map_metal,
            MapKind.ROUGHNESS: self.map_roughness,
            MapKind.AO: self.map_ao,
        }
        return frozenset(kind for kind, on in ticked.items() if on)

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        target = card_mesh(self)
        if target is not None:
            _draw_select(layout, self)
        layout.prop(self, "size", expand=True)
        row = layout.row(align=True)
        row.prop(self, "map_color", toggle=True)
        row.prop(self, "map_metal", toggle=True)
        row = layout.row(align=True)
        row.prop(self, "map_roughness", toggle=True)
        row.prop(self, "map_ao", toggle=True)
        self.draw_run(layout, GENERATE_TEXTURE_ID, texture_blocked(self, target))


def upstream[N: bpy.types.Node](card: bpy.types.Node, kind: type[N]) -> N | None:
    # The card wired into this card's first input, when it is of the given kind.
    links = card.inputs[0].links if card.inputs else ()
    source = links[0].from_node if links else None
    return source if isinstance(source, kind) else None


def upstream_image(card: bpy.types.Node) -> bpy.types.Node | None:
    # The Image, Part or Views card wired into this card's first input.
    return (
        upstream(card, WF_CreateNodeImage)
        or upstream(card, WF_CreateNodePart)
        or upstream(card, WF_CreateNodeViews)
    )


def wired_image(card: bpy.types.Node) -> bpy.types.Node:
    image = upstream_image(card)
    if image is None:
        raise ValueError(f"Connect an Image card (or a Part card) to the {card.bl_label} card.")
    return image


def parts_row(card: WF_CreateNodePart) -> tuple[WF_CreateNodeParts, int] | None:
    # The Parts card and the row that made this Part card.
    parts = upstream(card, WF_CreateNodeParts)
    if parts is None:
        return None
    index = next((i for i, item in enumerate(parts.items) if item.card == card.uid), None)
    return None if index is None else (parts, index)


def part_blocked(card: WF_CreateNodePart) -> str | None:
    found = parts_row(card)
    if found is None:
        return "Wire it from the Parts card that made it."
    parts, index = found
    if upstream_image(parts) is None:
        return "Connect an Image card to the Parts card."
    if not parts.items[index].name.strip():
        return "Give the part a name on the Parts card."
    return None


def _indexed(
    layout: bpy.types.UILayout, idname: str, text: str, icon: str, index: int, **names: str
) -> None:
    _operator(layout, idname, text, icon, index=index, **names)


def card_mesh(card: WF_CreateNodeTexture) -> bpy.types.Object | None:
    # The newest mesh of the 3D card wired into this card, while it is still in a scene.
    source = upstream(card, WF_CreateNodeMesh)
    obj = source.last_mesh if source is not None else None
    if obj is None or obj.type != "MESH" or not obj.users_scene:
        return None
    return obj


def texture_blocked(card: WF_CreateNodeTexture, obj: bpy.types.Object | None) -> str | None:
    # Why Generate is locked for the card's mesh (from card_mesh), or None when it can run.
    if not card.maps():
        return "Tick at least one map to make."
    if obj is None:
        return "Generate a mesh on the wired 3D card first."
    if obj.mode != "OBJECT":
        return "Leave Edit Mode to paint the mesh."
    if not obj.data.uv_layers:
        # The engine unwraps it and its mesh is replaced, which a shared or rigged mesh cannot take.
        if obj.data.users > 1:
            return "The mesh is shared with other objects; make it single user to paint it."
        if obj.data.shape_keys is not None or obj.vertex_groups:
            return "The mesh has shape keys or vertex groups; give it a UV map to paint it."
    return None


# The cards the user adds by hand; Part cards only come from the Parts card.
ADDABLE_CARDS = (
    WF_CreateNodeImage,
    WF_CreateNodeParts,
    WF_CreateNodeViews,
    WF_CreateNodeMesh,
    WF_CreateNodeTexture,
)

classes = (
    WF_CREATE_PG_part,
    WF_CREATE_PG_part_image,
    WF_CREATE_PG_view,
    WF_CREATE_PG_shaped,
    WF_CreateNodeImage,
    WF_CreateNodeParts,
    WF_CreateNodePart,
    WF_CreateNodeViews,
    WF_CreateNodeMesh,
    WF_CreateNodeTexture,
)
