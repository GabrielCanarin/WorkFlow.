import os
import time

from wf_create.core.keep import DAY_SECONDS
from wf_create.runtime.cleanup import delete_expired, move_to_temporary


def age(path, days: float) -> None:
    stamp = time.time() - days * DAY_SECONDS
    os.utime(path, (stamp, stamp))


def test_only_what_waited_more_than_a_week_is_deleted(tmp_path):
    old_run = tmp_path / "output" / "old"
    old_run.mkdir(parents=True)
    (old_run / "mesh.glb").write_bytes(b"x")
    age(old_run, 8)
    new_run = tmp_path / "output" / "new"
    new_run.mkdir()
    old_paste = tmp_path / "pasted" / "a.png"
    old_paste.parent.mkdir()
    old_paste.write_bytes(b"x")
    age(old_paste, 9)

    deleted = delete_expired([tmp_path / "output", tmp_path / "pasted", tmp_path / "none"])

    assert deleted == 2
    assert not old_run.exists()
    assert not old_paste.exists()
    assert new_run.exists()


def test_a_moved_folder_waits_a_full_week_from_the_move(tmp_path):
    folder = tmp_path / "textures" / "Shark"
    folder.mkdir(parents=True)
    (folder / "T_Shark_AO.png").write_bytes(b"x")
    age(folder, 30)

    moved = move_to_temporary(folder, tmp_path / "Temp")

    assert moved.parent == tmp_path / "Temp"
    assert (moved / "T_Shark_AO.png").is_file()
    assert not folder.exists()
    assert delete_expired([tmp_path / "Temp"]) == 0


def test_moving_twice_the_same_name_keeps_both(tmp_path):
    for _ in range(2):
        folder = tmp_path / "textures" / "Shark"
        folder.mkdir(parents=True)
        move_to_temporary(folder, tmp_path / "Temp")

    assert len(list((tmp_path / "Temp").iterdir())) == 2
