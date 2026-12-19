import pytest

from wf_create.core.part_prompts import (
    COLOR_PROBLEM,
    ITEM_PROBLEM,
    MAX_SUGGESTED,
    SUGGEST_PROMPT,
    Kind,
    Role,
    Subject,
    body_prompt,
    cleanup_prompt,
    fix_sentence,
    head_prompt,
    item_prompt,
    parse_subject,
    parse_suggestion,
    part_role,
    plain_name,
    singular,
)

WITCH = Subject("witch", Kind.PERSON)
WOLF = Subject("wolf", Kind.CREATURE)
CAR = Subject("car", Kind.OBJECT)


@pytest.mark.parametrize(
    ("name", "role"),
    [
        ("Body", Role.BODY),
        (" base  body ", Role.BODY),
        ("Main body", Role.BODY),
        ("Corpo", Role.BODY),
        ("Head", Role.HEAD),
        ("cabeça", Role.HEAD),
        ("Hair", Role.HAIR),
        ("Body armor", Role.ITEM),
    ],
)
def test_part_role_reads_the_name(name, role):
    assert part_role(name) == role


@pytest.mark.parametrize(
    ("name", "plain"),
    [
        ("Green dress", "dress"),
        ("dark  Grey boots", "boots"),
        ("Wheel", "Wheel"),
        ("Red", "Red"),
        ("Tail light", "Tail light"),
        ("Red brake light", "brake light"),
    ],
)
def test_plain_name_drops_colour_words(name, plain):
    assert plain_name(name) == plain


def test_suggest_prompt_asks_for_the_subject_first():
    assert SUGGEST_PROMPT.startswith("First line: what the main subject is")


def test_a_person_suggestion_starts_with_body_head_and_hair():
    suggestion = parse_suggestion("young witch | PERSON\nHat\nhead\nGreen dress\nHair\nBoots\n")

    assert suggestion.subject == Subject("young witch", Kind.PERSON)
    assert suggestion.names == ("Body", "Head", "Hair", "Hat", "Dress", "Boots")


def test_a_creature_suggestion_starts_with_the_body():
    suggestion = parse_suggestion("Wolf | creature\nSaddle")

    assert suggestion.subject == Subject("wolf", Kind.CREATURE)
    assert suggestion.names == ("Body", "Saddle")


def test_an_object_suggestion_starts_with_one_main_body():
    suggestion = parse_suggestion("red sports car | OBJECT\nBody\nwheels\nGlass")

    assert suggestion.subject == Subject("sports car", Kind.OBJECT)
    assert suggestion.names == ("Main body", "Wheels", "Glass")


def test_a_kind_alone_gets_a_generic_subject_name():
    assert parse_suggestion("OBJECT\nhandle").subject == Subject("object", Kind.OBJECT)


def test_a_suggestion_without_a_subject_line_keeps_only_items():
    suggestion = parse_suggestion("1. Hat\n- Cloak\n\n* hat\nBoots.\nhead\n")

    assert suggestion.subject is None
    assert suggestion.names == ("Hat", "Cloak", "Boots")


def test_a_suggestion_caps_the_list_and_drops_long_lines():
    lines = [f"part {index}" for index in range(20)] + ["x" * 80]

    names = parse_suggestion("\n".join(lines)).names

    assert len(names) == MAX_SUGGESTED
    assert all(len(name) < 40 for name in names)


def test_a_suggestion_of_nothing_is_empty():
    assert parse_suggestion(None).names == ()
    assert parse_suggestion("").subject is None


def test_a_suggestion_drops_anatomy_and_surface_details():
    owl = parse_suggestion("owl | CREATURE\nWings\nFeet\nBeak\nTail\nSaddle\nArm ribbon")
    axe = parse_suggestion("axe | OBJECT\nBlade\nCarved runes\nHandle\nMetal bands")

    assert owl.names == ("Body", "Saddle", "Arm ribbon")
    assert axe.names == ("Main body", "Blade", "Handle", "Metal bands")


def test_a_creature_keeps_its_hair_when_suggested():
    demon = parse_suggestion("demon | CREATURE\nMask\nLong hair\nHorns")

    assert demon.names == ("Body", "Mask", "Long hair")


@pytest.mark.parametrize("text", ["owl | CREATURE\nWings\nBeak", "vase | OBJECT", "cat | CREATURE"])
def test_a_creature_or_object_with_nothing_to_take_off_gets_no_rows(text):
    assert parse_suggestion(text).names == ()


def test_a_person_with_nothing_to_take_off_still_gets_body_head_and_hair():
    assert parse_suggestion("mannequin | PERSON").names == ("Body", "Head", "Hair")


@pytest.mark.parametrize(
    ("line", "subject"),
    [
        ("young witch | PERSON", Subject("young witch", Kind.PERSON)),
        ("- red fox | creature.", Subject("fox", Kind.CREATURE)),
        ("OBJECT", Subject("object", Kind.OBJECT)),
        ("a witch", None),
    ],
)
def test_parse_subject_reads_the_name_and_kind(line, subject):
    assert parse_subject(line) == subject


def test_an_item_prompt_keeps_the_part_in_place_and_erases_the_rest():
    prompt = item_prompt(WITCH, "dress", ("hat", "boots"), worn=False)

    assert prompt.startswith("Erase the witch from image 1 and keep ONLY the dress")
    assert "Erase the body and the hat, boots." in prompt
    assert "copy it exactly as it looks in image 1" in prompt
    assert "lining" not in prompt


def test_a_worn_item_prompt_asks_for_the_lining_and_no_skin():
    prompt = item_prompt(WITCH, "dress", (), worn=True)

    assert "Erase the body and the everything else." in prompt
    assert "dark inside lining of the dress" in prompt
    assert "no skin anywhere" in prompt


def test_an_object_piece_is_taken_apart():
    prompt = item_prompt(Subject("old lantern", Kind.OBJECT), "handle", ("glass",), worn=True)

    assert prompt.startswith("Image 1 shows an old lantern. Take it apart and keep only its handle")
    assert "remove the glass and everything else" in prompt
    assert "lining" not in prompt


def test_body_prompts_follow_the_kind():
    assert "mannequin in image 2" in body_prompt(WITCH, ("hat",))
    assert "(hat)" in body_prompt(WITCH, ("hat",))
    assert "mannequin" not in body_prompt(WOLF, ())
    assert "remove its wheels, glass completely" in body_prompt(CAR, ("wheels", "glass"))


def test_no_prompt_names_the_back_view():
    prompts = [
        item_prompt(WITCH, "dress", ("hat",), worn=True),
        body_prompt(WITCH, ()),
        body_prompt(WOLF, ()),
        body_prompt(CAR, ()),
        head_prompt(WITCH),
        cleanup_prompt(WITCH, "dress"),
    ]

    assert not any("back view" in prompt or "its back" in prompt for prompt in prompts)
    assert all(prompt.endswith("no text.") for prompt in prompts)


def test_each_problem_has_one_fix_sentence():
    assert fix_sentence(COLOR_PROBLEM, "dress") == (
        " The dress keeps exactly the same colors as in image 1."
    )
    assert "The belt must be erased" in fix_sentence(ITEM_PROBLEM + "belt", "dress")
    # Skin and hair are fixed by editing the drawing, not by a sentence.
    assert fix_sentence("skin", "dress") == ""


@pytest.mark.parametrize(
    ("name", "one"),
    [
        ("Boots", "Boot"),
        ("foxy ears", "foxy ear"),
        ("Wings", "Wing"),
        ("Accessories", "Accessory"),
        ("Dress", "Dress"),
        ("Shorts", "Shorts"),
        ("Glasses", "Glasses"),
        ("Sword", "Sword"),
        ("Cactus", "Cactus"),
    ],
)
def test_singular_names_one_of_a_pair_but_not_a_one_piece_item(name, one):
    assert singular(name) == one
