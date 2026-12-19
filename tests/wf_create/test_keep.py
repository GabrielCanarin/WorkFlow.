from pathlib import Path

import pytest

from wf_create.core.keep import (
    DAY_SECONDS,
    MAX_AGE_DAYS,
    expired,
    is_inside,
    kept_name,
    made_textures,
)


def test_a_file_older_than_seven_days_has_expired():
    now = 1_000_000_000.0

    assert expired(now - MAX_AGE_DAYS * DAY_SECONDS - 1, now)
    assert not expired(now - MAX_AGE_DAYS * DAY_SECONDS + 60, now)


def test_a_kept_copy_never_takes_the_name_of_another_file():
    assert kept_name("Dress", ".png", set()) == "Dress.png"
    assert kept_name("Dress", ".png", {"dress.png"}) == "Dress_2.png"
    assert kept_name("Dress", ".png", {"Dress.png", "Dress_2.png"}) == "Dress_3.png"


def test_a_kept_copy_has_a_path_safe_name():
    assert kept_name('Hat: "big"', ".png", set()).endswith(".png")
    assert ":" not in kept_name('Hat: "big"', ".png", set())


@pytest.mark.parametrize(
    ("path", "folder", "expected"),
    [
        (Path("/a/b/c.png"), Path("/a"), True),
        (Path("/a/b/c.png"), Path("/a/b"), True),
        (Path("/ab/c.png"), Path("/a"), False),
        (Path("/x/c.png"), Path("/a"), False),
    ],
)
def test_inside_a_folder(path, folder, expected):
    assert is_inside(path, folder) is expected


def test_only_a_folder_of_add_on_textures_counts_as_made_by_it():
    assert made_textures("Shark", ["T_Shark_BaseColor.png", "T_Shark_AO.png"])
    assert not made_textures("Shark", ["T_Shark_BaseColor.png", "notes.txt"])
    assert not made_textures("Shark", [])
