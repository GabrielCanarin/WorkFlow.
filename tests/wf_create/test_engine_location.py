from pathlib import Path

from wf_create.core.engine_location import default_engine_root, pasted_image_path, temporary_folder

HOME = Path("/home/ana")


def test_default_engine_root_on_windows_uses_local_app_data():
    env = {"LOCALAPPDATA": "C:/Users/Ana/AppData/Local"}

    root = default_engine_root(True, env, HOME)

    assert root == Path("C:/Users/Ana/AppData/Local") / "WorkFlow" / "Engine"


def test_default_engine_root_on_windows_falls_back_to_the_home_folder():
    root = default_engine_root(True, {}, HOME)

    assert root == HOME / "AppData" / "Local" / "WorkFlow" / "Engine"


def test_default_engine_root_on_windows_ignores_an_empty_variable():
    root = default_engine_root(True, {"LOCALAPPDATA": ""}, HOME)

    assert root == HOME / "AppData" / "Local" / "WorkFlow" / "Engine"


def test_default_engine_root_elsewhere_uses_the_xdg_data_home():
    root = default_engine_root(False, {"XDG_DATA_HOME": "/data/xdg"}, HOME)

    assert root == Path("/data/xdg") / "WorkFlow" / "Engine"


def test_default_engine_root_elsewhere_falls_back_to_local_share():
    root = default_engine_root(False, {}, HOME)

    assert root == HOME / ".local" / "share" / "WorkFlow" / "Engine"


def test_pasted_image_path_sits_beside_the_engine_folder():
    engine = Path("C:/Users/Ana/AppData/Local") / "WorkFlow" / "Engine"

    path = pasted_image_path(engine, "1f2e")

    assert path == Path("C:/Users/Ana/AppData/Local") / "WorkFlow" / "Pasted" / "1f2e.png"


def test_files_waiting_to_be_deleted_sit_beside_the_engine():
    root = Path("/data/WorkFlow/Engine")

    assert temporary_folder(root) == Path("/data/WorkFlow/Temp")
