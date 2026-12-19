import bpy

from . import edit_parts, generate_parts, generate_views, run_flow, suggest_parts
from .add_linked_card import WF_CREATE_OT_add_linked_card
from .background_downloads import WF_CREATE_OT_resume_downloads, WF_CREATE_OT_stop_downloads
from .cancel_generation import WF_CREATE_OT_cancel_generation
from .cancel_install import WF_CREATE_OT_cancel_install
from .generate import WF_CREATE_OT_generate
from .generate_texture import WF_CREATE_OT_generate_texture
from .install_engine import WF_CREATE_OT_install_engine
from .link_drag import WF_CREATE_OT_link_drag
from .load_image import WF_CREATE_OT_load_image
from .model_folders import WF_CREATE_OT_add_model_folder, WF_CREATE_OT_remove_model_folder
from .open_canvas import WF_CREATE_OT_open_canvas, unregister_timer
from .paste_image import WF_CREATE_OT_paste_image
from .remove_engine import WF_CREATE_OT_remove_engine
from .select_mesh import WF_CREATE_OT_select_mesh
from .start_engine import WF_CREATE_OT_start_engine

classes = (
    WF_CREATE_OT_install_engine,
    WF_CREATE_OT_cancel_install,
    WF_CREATE_OT_stop_downloads,
    WF_CREATE_OT_resume_downloads,
    WF_CREATE_OT_start_engine,
    WF_CREATE_OT_remove_engine,
    WF_CREATE_OT_add_model_folder,
    WF_CREATE_OT_remove_model_folder,
    WF_CREATE_OT_load_image,
    WF_CREATE_OT_paste_image,
    WF_CREATE_OT_link_drag,
    WF_CREATE_OT_add_linked_card,
    WF_CREATE_OT_select_mesh,
    WF_CREATE_OT_open_canvas,
    WF_CREATE_OT_generate,
    WF_CREATE_OT_generate_texture,
    WF_CREATE_OT_cancel_generation,
    *edit_parts.classes,
    *suggest_parts.classes,
    *generate_parts.classes,
    *generate_views.classes,
    *run_flow.classes,
)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    run_flow.register()


def unregister() -> None:
    run_flow.unregister()
    unregister_timer()
    _unregister_classes()
