from collections.abc import Sequence
from pathlib import Path

import pytest

from wf_create.core.part_prompts import (
    BALD_PROMPT,
    COLOR_PROBLEM,
    HAIR_PROMPT,
    ITEM_PROBLEM,
    SKIN_PROBLEM,
    Kind,
    Subject,
    erase_prompt,
    figure_hair_prompt,
    parse_items,
    uncover_prompt,
)
from wf_create.core.parts_graph import ITEM_SIZE, PART_SIZE
from wf_create.runtime import part_agent
from wf_create.runtime.part_agent import (
    Ask,
    Attempt,
    Drawer,
    Edit,
    Judge,
    best_of,
    part_key,
    plan_item,
    read_subject,
    run_tasks,
)

WITCH = Subject("witch", Kind.PERSON)
CAR = Subject("car", Kind.OBJECT)
REFERENCE = Path("source.png")
MANNEQUIN = Path("mannequin.png")


class FakeTools:
    # Draws numbered files and answers each question with the first rule whose words it contains.
    def __init__(self, answers: Sequence[tuple[str, str]] = (), bad: set[str] = frozenset()):
        self.answers = list(answers)
        # Drawings on which the judge finds every problem it asks about.
        self.bad = set(bad)
        self.edits: list[Edit] = []
        self.asks: list[Ask] = []
        # The kind of each batch, to count how often the engine would swap models.
        self.batches: list[str] = []

    def reference(self) -> Path:
        return REFERENCE

    def mannequin(self) -> Path:
        return MANNEQUIN

    def edit(self, edits):
        self.batches.append("edit")
        drawn = []
        for edit in edits:
            self.edits.append(edit)
            number = len(self.edits)
            drawn.append([Path(f"edit{number}_{n}.png") for n in range(edit.count)])
        return drawn

    def ask(self, asks):
        self.batches.append("ask")
        self.asks += asks
        return [[self._answer(ask.image, q.text) for q in ask.questions] for ask in asks]

    def _answer(self, image: Path, text: str) -> str:
        for words, answer in self.answers:
            if words in text:
                return answer
        if image.name in self.bad:
            return "NO" if "same colors" in text else "YES"
        return "YES" if "same colors" in text else "NO"


def prompts(tools: FakeTools) -> list[str]:
    return [edit.prompt for edit in tools.edits]


def draw(tools: FakeTools, names: Sequence[str], count: int = 1, subject=WITCH, known=None):
    drawer = Drawer(tools, subject, known or names, 1)
    done = run_tasks(tools, drawer.tasks(names, count), lambda finished, message: None)
    return [done[part_key(name, index)] for index, name in enumerate(names)]


def run_one(tools: FakeTools, task):
    return run_tasks(tools, {"x#0": task}, lambda finished, message: None)["x#0"]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("A pointed hat, a dress, the boots, NONE", ["pointed hat", "dress", "boots"]),
        ("1. Hat\n- belt; hat\n", ["hat", "belt"]),
        ("3 buttons, - cape", ["3 buttons", "cape"]),
        ("NONE", []),
        ("No.", []),
        ("", []),
    ],
)
def test_items_reads_a_list_answer(text, found):
    assert parse_items(text) == found


def test_read_subject_keeps_the_card_subject_or_asks_with_the_worn_list():
    tools = FakeTools([("main subject", "red fox | CREATURE"), ("wears", "top, shorts")])

    assert read_subject(tools, WITCH) == (WITCH, ["top", "shorts"])
    assert read_subject(tools, None) == (Subject("fox", Kind.CREATURE), ["top", "shorts"])
    assert len(tools.asks[-1].questions) == 2
    assert read_subject(FakeTools([("main subject", "?")]), None)[0].kind is Kind.PERSON
    assert read_subject(FakeTools([("main subject", "car | OBJECT")]), None)[1] == []


def test_plan_item_erases_what_is_not_anatomy_or_a_piece_of_the_part():
    tools = FakeTools(
        [
            ("touch, cover or overlap", "belt, hands, sleeve, staff"),
            ("is the belt a piece", "YES"),
            ("worn on the body", "YES"),
        ]
    )

    plan = run_one(
        tools, plan_item(REFERENCE, WITCH, "dress", ["hat", "dress", "boots"], ["Hat", "Cape"])
    )

    assert plan.erase == ("hat", "boots", "sleeve", "staff", "cape")
    assert plan.worn


def test_plan_item_of_an_object_is_never_worn():
    tools = FakeTools([("worn on the body", "YES")])

    assert not run_one(tools, plan_item(REFERENCE, CAR, "wheel", [], [])).worn


def attempt(tools: FakeTools, repairs=None) -> Attempt:
    def drawing(count: int, round_: int, fixes: str) -> Edit:
        return Edit(REFERENCE, "Keep the hat." + fixes, count, round_, "Drawing the hat")

    judge = Judge(
        (part_agent.Question("same colors?"),), (COLOR_PROBLEM,), frozenset({COLOR_PROBLEM})
    )
    return Attempt(drawing, judge, "hat", repairs or {})


def test_best_of_redraws_only_the_failed_slot_with_its_fix():
    tools = FakeTools(bad={"edit1_1.png"})

    result = run_one(tools, best_of(attempt(tools), 2))

    assert result == [Path("edit1_0.png"), Path("edit2_0.png")]
    again = tools.edits[1]
    assert again.prompt == "Keep the hat. The hat keeps exactly the same colors as in image 1."
    assert (again.count, again.seed) == (1, 1)


def test_best_of_keeps_the_first_drawing_when_every_round_fails():
    tools = FakeTools(bad={"edit1_0.png", "edit2_0.png", "edit3_0.png"})

    assert run_one(tools, best_of(attempt(tools), 1)) == [Path("edit1_0.png")]
    assert len(tools.edits) == part_agent.ROUNDS


def test_best_of_repairs_the_drawing_instead_of_redrawing():
    tools = FakeTools(bad={"edit1_0.png"})

    def repair(image: Path, number: int) -> Edit:
        return Edit(image, "Clean it.", 1, number, "Cleaning the hat")

    result = run_one(tools, best_of(attempt(tools, {COLOR_PROBLEM: repair}), 1))

    assert result == [Path("edit2_0.png")]
    assert (tools.edits[1].image, tools.edits[1].prompt) == (Path("edit1_0.png"), "Clean it.")


def test_a_worn_item_is_checked_for_skin_close_up_and_cleaned():
    tools = FakeTools([("worn on the body", "YES"), ("wears", "hat")], bad={"edit1_0.png"})

    assert draw(tools, ["Dress", "Hat"][:1], known=["Dress", "Hat"]) == [[Path("edit2_0.png")]]
    assert prompts(tools)[0].startswith("Erase the witch from image 1 and keep ONLY the Dress")
    assert prompts(tools)[1].startswith("Image 1 shows a Dress on an invisible witch")
    judged = [ask for ask in tools.asks if ask.framed][-1]
    assert sum(q.region is not None for q in judged.questions) == len(part_agent.TILES)
    assert any("Is there a hat" in q.text for q in judged.questions)


def test_something_left_in_a_drawing_is_erased_alone_from_it():
    tools = FakeTools([("wears", "belt"), ("worn on the body", "NO"), ("Is there a belt", "YES")])

    draw(tools, ["Staff"])

    assert prompts(tools)[1] == erase_prompt("belt")
    assert tools.edits[1].image == Path("edit1_0.png")


def test_a_person_body_uses_the_mannequin_and_is_made_bald():
    tools = FakeTools([("any hair on this head", "YES")])

    draw(tools, ["Body"])

    assert tools.edits[0].second == MANNEQUIN
    assert prompts(tools)[1] == BALD_PROMPT


def test_head_and_hair_come_from_one_head_with_its_hair():
    tools = FakeTools()

    draw(tools, ["Head", "Hair"])

    assert prompts(tools)[0].startswith("Show only the head of the witch")
    assert tools.edits[0].image == REFERENCE
    assert prompts(tools)[1:] == [BALD_PROMPT, HAIR_PROMPT]
    assert tools.edits[1].image == tools.edits[2].image == Path("edit1_0.png")


def test_a_masked_head_is_uncovered_by_editing_the_drawn_head():
    tools = FakeTools([("Is there a mask", "YES")])

    draw(tools, ["Head"])

    assert prompts(tools)[1] == uncover_prompt(WITCH)
    assert tools.edits[1].image == Path("edit1_0.png")
    # The whole figure shows the editor the face's art style.
    assert tools.edits[1].second == REFERENCE


def test_an_object_main_body_takes_off_the_other_rows():
    tools = FakeTools()

    draw(tools, ["Main body"], subject=CAR, known=["Main body", "Wheels", "Glass"])

    assert "remove its wheels, glass completely" in prompts(tools)[0]


def test_every_part_is_drawn_in_one_batch_and_checked_in_one_batch():
    tools = FakeTools([("wears", "hat, boots")])

    result = draw(tools, ["Body", "Head", "Hair", "Hat", "Boots"], count=2)

    assert [len(images) for images in result] == [2, 2, 2, 2, 2]
    # Read the image, plan the items, draw the body, items and head, check them, ask whether each
    # item came as a pair, then draw the bald head and the hair from the head and check those.
    assert tools.batches == ["ask", "ask", "ask", "edit", "ask", "ask", "edit", "ask"]


def test_an_item_drawn_as_a_pair_keeps_only_the_better_one():
    tools = FakeTools([("two or more copies of the same Boot", "YES"), ("LEFT one or", "RIGHT")])

    assert draw(tools, ["Boots"]) == [[Path("edit2_0.png")]]
    assert prompts(tools)[-1].startswith("Erase the left Boot completely")
    assert "Keep only the right Boot" in prompts(tools)[-1]


def test_an_item_and_the_head_are_drawn_from_close_ups_of_where_they_are():
    tools = FakeTools(
        [("Locate the head", "[465, 380, 532, 460]"), ("Locate the", "[480, 456, 507, 472]")]
    )

    draw(tools, ["Head", "Necklace"])

    regions = {edit.prompt.split()[0]: edit.region for edit in tools.edits}
    assert regions["Show"] == (408, 328, 205)
    assert regions["Erase"] == (403, 373, 205)
    # The bald head is drawn from the drawn head, not from the subject.
    assert regions["Make"] is None


def test_the_body_takes_off_every_listed_item_even_wings_that_count_as_anatomy():
    tools = FakeTools()

    draw(tools, ["Body"], known=["Body", "Wings", "Mask", "Hair"])

    assert "accessories (wings, mask, all of its hair)" in prompts(tools)[0]
    assert any(
        "Is there a wings" in q.text or "Is there wings" in q.text
        for a in tools.asks
        for q in a.questions
    )


def test_wings_are_never_drawn_as_worn_even_when_the_model_says_so():
    tools = FakeTools([("worn on the body", "YES")])

    draw(tools, ["Wings"])

    assert "dark inside lining" not in prompts(tools)[0]


def test_an_item_drawn_alone_is_kept_as_drawn():
    tools = FakeTools()

    assert draw(tools, ["Sword"]) == [[Path("edit1_0.png")]]
    assert len(tools.edits) == 1


def test_two_rows_with_one_name_get_their_own_drawings():
    tools = FakeTools()

    first, second = draw(tools, ["Hat", "Hat"])

    assert first != second


def test_skin_and_items_weigh_more_than_colour():
    assert part_agent.score((SKIN_PROBLEM,)) > part_agent.score((ITEM_PROBLEM + "x",))
    assert part_agent.score((ITEM_PROBLEM + "x",)) > part_agent.score((COLOR_PROBLEM,))
    assert part_agent.score(()) == 0


def test_items_draw_smaller_than_the_body_head_and_hair():
    tools = FakeTools()

    draw(tools, ["Body", "Head", "Hat"])

    sizes = {edit.prompt.split()[0]: edit.size for edit in tools.edits}
    assert sizes["Turn"] == sizes["Show"] == PART_SIZE
    assert sizes["Erase"] == ITEM_SIZE < PART_SIZE


def test_a_creature_with_a_hair_row_has_its_hair_taken_off_the_body():
    tools = FakeTools([("any hair on this head", "YES")])

    draw(tools, ["Body"], subject=Subject("demon", Kind.CREATURE), known=["Body", "Hair"])

    assert "all of its hair" in prompts(tools)[0]
    assert prompts(tools)[1] == BALD_PROMPT


def test_long_hair_is_drawn_from_a_close_up_of_all_of_it():
    tools = FakeTools(
        [("Locate the hair", "[300, 100, 700, 900]"), ("Locate the head", "[420, 100, 580, 250]")]
    )

    draw(tools, ["Hair"])

    hair = next(edit for edit in tools.edits if "empty wig" in edit.prompt)
    assert hair.image == REFERENCE
    assert hair.prompt == figure_hair_prompt(WITCH)


def test_short_hair_is_drawn_from_the_head():
    tools = FakeTools(
        [("Locate the hair", "[400, 90, 600, 300]"), ("Locate the head", "[420, 100, 580, 250]")]
    )

    draw(tools, ["Hair"])

    assert prompts(tools)[-1] == HAIR_PROMPT
    assert tools.edits[-1].image == Path("edit1_0.png")
