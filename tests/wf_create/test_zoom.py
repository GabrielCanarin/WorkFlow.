import pytest

from wf_create.core.zoom import close_up, parse_box, reaches_below


@pytest.mark.parametrize(
    ("text", "box"),
    [
        ("[465, 380, 532, 460]", (465, 380, 532, 460)),
        ("The head is at (465,380),(532,460).", (465, 380, 532, 460)),
        ("[10, 20, 5, 30]", None),
        ("[0, 0, 1200, 30]", None),
        ("NO", None),
        (None, None),
    ],
)
def test_parse_box_reads_four_numbers_on_the_0_to_1000_grid(text, box):
    assert parse_box(text) == box


def test_close_up_is_a_square_around_the_box_with_its_margin():
    x, y, side = close_up("[400, 300, 500, 420]", 1000, 2.5)

    assert side == 300
    assert (x, y) == (300, 210)


def test_close_up_of_a_tiny_part_keeps_a_fifth_of_the_frame():
    assert close_up("[508, 783, 525, 792]", 1000, 1.6)[2] == 200


def test_close_up_stays_inside_the_frame():
    x, y, side = close_up("[0, 950, 40, 1000]", 1000, 1.6)

    assert (x, y + side) == (0, 1000)


def test_a_part_that_fills_the_frame_gets_no_close_up():
    assert close_up("[53, 175, 947, 602]", 1000, 1.6) is None


def test_reaches_below_compares_the_heights_of_two_boxes():
    assert reaches_below("[300, 100, 700, 900]", "[420, 100, 580, 250]", 2.0)
    assert not reaches_below("[400, 90, 600, 300]", "[420, 100, 580, 250]", 2.0)
    assert not reaches_below("no box", "[420, 100, 580, 250]", 2.0)
