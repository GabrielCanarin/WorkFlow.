import bpy

from . import add_menu, flow_bar
from .panel import WF_CREATE_PT_engine

classes = (WF_CREATE_PT_engine,)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    add_menu.register()
    flow_bar.register()


def unregister() -> None:
    flow_bar.unregister()
    add_menu.unregister()
    _unregister_classes()
