# Every sentence the Parts card sends to the AIs: the suggestion, the questions the vision model
# answers, and the image editor's prompts. One plain template per kind of part, never per subject;
# the editor copies the part from the image itself, since written descriptions of it brought wrong
# colors and shapes into the drawing (real PC tests).
import re
from dataclasses import dataclass
from enum import Enum

MAX_SUGGESTED = 8
_MAX_NAME_LENGTH = 40


class Kind(Enum):
    PERSON = "PERSON"
    CREATURE = "CREATURE"
    OBJECT = "OBJECT"


class Role(Enum):
    BODY = "body"
    HEAD = "head"
    HAIR = "hair"
    ITEM = "item"


@dataclass(frozen=True)
class Subject:
    name: str
    kind: Kind


@dataclass(frozen=True)
class Suggestion:
    subject: Subject | None
    names: tuple[str, ...]


SUGGEST_PROMPT = (
    "First line: what the main subject is in 2 to 4 English words, then ' | ', then PERSON if it "
    "is a human or humanoid character, CREATURE if it is an animal or another creature, otherwise "
    "OBJECT. Then list the separate parts of the main subject that a 3D artist would model as "
    "their own pieces: for a person or creature only what could be taken off it (what it wears, "
    "carries or holds, and its hair); for an object its solid pieces (for example shell, wheels, "
    "windows, handles). Never list anatomy (arms, legs, wings, tail, beak, eyes, ears, horns) or "
    "surface details (runes, engravings, patterns, logos). If nothing can be taken off, write "
    f"nothing after the first line. Answer with one short English name per line, at most "
    f"{MAX_SUGGESTED} lines, no colors, no numbering, no extra words."
)
# The model lists anatomy and surface details even when told not to (real PC tests), so the code
# drops a name whose last word is one of them.
ANATOMY = frozenset(
    [
        "arm",
        "arms",
        "leg",
        "legs",
        "foot",
        "feet",
        "hand",
        "hands",
        "finger",
        "fingers",
        "toe",
        "toes",
        "wing",
        "wings",
        "tail",
        "tails",
        "beak",
        "eye",
        "eyes",
        "ear",
        "ears",
        "horn",
        "horns",
        "claw",
        "claws",
        "paw",
        "paws",
        "fur",
        "tooth",
        "teeth",
        "tentacle",
        "tentacles",
        "antenna",
        "antennae",
        "antennas",
        "nose",
        "mouth",
        "whisker",
        "whiskers",
        "fin",
        "fins",
        "scale",
        "scales",
        "feather",
        "feathers",
        "neck",
        "torso",
        "belly",
        "skin",
        "abdomen",
        "thorax",
    ]
)
_DETAILS = frozenset(
    [
        "rune",
        "runes",
        "engraving",
        "engravings",
        "carving",
        "carvings",
        "pattern",
        "patterns",
        "logo",
        "logos",
        "decal",
        "decals",
        "stitching",
        "marking",
        "markings",
        "texture",
        "textures",
    ]
)
# The model skips the body even when asked (real PC tests), so the code adds what a kind needs.
_ADDED = {
    Kind.PERSON: ("Body", "Head", "Hair"),
    Kind.CREATURE: ("Body",),
    Kind.OBJECT: ("Main body",),
}
_ROLE_NAMES = {
    Role.BODY: {"body", "base body", "bare body", "full body", "main body", "corpo"},
    Role.HEAD: {"head", "face", "bald head", "cabeça", "cabeca", "rosto"},
    Role.HAIR: {"hair", "hairstyle", "cabelo"},
}
# Colour words pull the editor to that colour even when the image disagrees (a dark dress named
# "green dress" came out green), so prompts name parts without them.
_COLORS = re.compile(
    r"\b(?:black|white|gr[ae]y|silver|gold(?:en)?|red|crimson|orange|yellow|green|blue|navy|"
    r"purple|violet|pink|brown|beige|tan|dark|light|bright|pale)\b",
    re.IGNORECASE,
)
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_LIST_SPLIT = re.compile(r"[,\n;]")
_ARTICLE = re.compile(r"^(?:a|an|the|her|his|its|their)\s+")
_NOTHING = frozenset(["none", "no", "nothing", "n/a"])


def part_role(name: str) -> Role:
    key = " ".join(name.lower().split())
    return next((role for role, names in _ROLE_NAMES.items() if key in names), Role.ITEM)


def plain_name(name: str) -> str:
    # Colour words bias the drawing, but the last word names the part ("tail light" stays).
    *words, last = name.split() or [""]
    return " ".join([word for word in words if not _COLORS.fullmatch(word)] + [last])


SUBJECT_QUESTION = (
    "What is the main subject of this picture? Answer in one line: what it is in 2 to 4 English "
    "words, then ' | ', then PERSON if it is a human or humanoid character, CREATURE if it is an "
    "animal or another creature, otherwise OBJECT."
)
WORN_QUESTION = (
    "List everything this character wears, holds or carries, from the top of the head down to "
    "the feet: every piece of clothing, armor, cloth, strap, belt, sock, stocking, glove, "
    "jewelry, and every held or carried item. Write only short names separated by commas."
)
_LOOK = " Plain white background, soft even light, no shadow, no floor, no text."
# The judge is a small vision model: it misses small hands on a whole picture but finds them in
# close-ups, and it answers yes or no far better than it describes what is wrong (real PC tests).
YES_NO = " Answer only YES or NO."


def near_question(part: str) -> str:
    return (
        f"Which other items touch, cover or overlap the {part} in this picture? Write only short "
        "names separated by commas, or NONE."
    )


def piece_of_question(item: str, part: str) -> str:
    return (
        f"In this picture, is the {item} a piece of the {part} itself (attached to it or part of "
        "the same garment or object)?" + YES_NO
    )


def worn_question(part: str) -> str:
    return (
        f"Is the {part} worn on the body, like clothing, armor, shoes or jewelry, rather than "
        "held, carried or grown?" + YES_NO
    )


def item_prompt(subject: Subject, part: str, erase: tuple[str, ...], worn: bool) -> str:
    # "Erase everything else and keep only the part in place" kept the pose and angle of tails,
    # sleeves and swords; "draw the part" or "extract the part" curled tails and dropped sleeves.
    if subject.kind is Kind.OBJECT:
        return _object_piece(subject, part, erase)
    removed = ", ".join(erase) or "everything else"
    prompt = (
        f"Erase the {subject.name} from image 1 and keep ONLY the {part}, in exactly the same "
        f"place, pose, size and shape as in image 1. Erase the body and the {removed}. The "
        f"{part}: copy it exactly as it looks in image 1, with the same outline, colors, materials "
        "and every detail, adding no piece it does not have there. Anything that was in front of "
        f"the {part} is removed, and the {part} behind it is completed the way it continues, "
        "never with the removed things painted on it."
    )
    if worn:
        prompt += (
            f" It keeps exactly the shape it has on the body in image 1. Where the body was inside "
            f"it, show the dark inside lining of the {part}: every opening is empty, no skin "
            "anywhere."
        )
    return prompt + _LOOK


def _object_piece(subject: Subject, part: str, erase: tuple[str, ...]) -> str:
    # "Take it apart and keep only" isolates a piece; "draw only its X" brought back the whole
    # object for an axe handle and a lantern handle (real PC tests).
    removed = (
        f"remove the {', '.join(erase)} and everything else"
        if erase
        else ("remove everything else")
    )
    return (
        f"Image 1 shows {_a(subject.name)}. Take it apart and keep only its {part}: {removed}, so "
        f"that only the {part} is left, in exactly the same place, angle and size as in image 1. "
        f"Copy the {part} exactly as it looks in image 1, with the same shape, colors, materials "
        "and every detail, including what was hidden behind the removed pieces. If there are "
        "several of them, keep only one." + _LOOK
    )


def body_prompt(subject: Subject, erase: tuple[str, ...]) -> str:
    removed = f" ({', '.join(erase)})" if erase else ""
    if subject.kind is Kind.OBJECT:
        pieces = ", ".join(erase) or "separate pieces"
        return (
            f"Image 1 shows {_a(subject.name)}. Take it apart: remove its {pieces} completely, as "
            "if they were unbolted and taken away. Keep what is left, the bare "
            f"{subject.name} body, exactly as it is in image 1: the same place, angle, shape, "
            "size, colors and materials. Where a removed part was, show the empty opening or bare "
            "mounting surface it left. None of the removed parts may appear anywhere." + _LOOK
        )
    if subject.kind is Kind.CREATURE:
        return (
            f"Turn the {subject.name} in image 1 into its bare body: remove everything it wears, "
            f"carries or holds{removed}. Keep exactly the same body shape, proportions, pose, "
            "colors, skin, fur or scales, face and art style as in image 1." + _LOOK
        )
    return (
        f"Turn the {subject.name} in image 1 into its bare base body for 3D modeling, shaped like "
        "the mannequin in image 2: remove all clothes, armor, shoes, socks, gloves, hats and "
        f"accessories{removed}. Keep exactly the same body shape, proportions, height, pose with "
        f"the arms where they are in image 1, skin color, face and art style as the {subject.name} "
        "in image 1. Smooth simple bare skin like a doll, without anatomical details, simple bare "
        "hands and feet. Same front view." + _LOOK
    )


def head_prompt(subject: Subject) -> str:
    # The head is drawn once with its hair; the bald head and the hair alone both come from it, so
    # neither is drawn straight from the whole figure (which kept the hair on the bald head).
    return (
        f"Show only the head of the {subject.name} in image 1, with its hair exactly as it is, but "
        "with nothing on the head: no hat, helmet, hood, headband or mask. Keep exactly the same "
        "face, eyes, expression, hairstyle, hair color, skin and art style. If the face is covered "
        f"in image 1, draw a plain face that fits the {subject.name}. Cut cleanly at the neck: no "
        "collar, clothing, armor or shoulders. Front view, the whole head and hair centered with "
        "white space around it." + _LOOK
    )


def uncover_prompt(subject: Subject) -> str:
    # Run on the drawn head: from the whole figure the editor keeps a full mask as the face (real
    # PC test), but asked alone on the head it takes the mask off.
    # Image 2 is the whole figure: alone, "a natural face" came back as a realistic adult on a
    # stylised child (real PC test).
    return (
        f"Take off everything the {subject.name} in image 1 wears on the head and face: remove the "
        "whole mask, hat, helmet or hood, with everything attached to it, and draw the face that "
        f"was hidden under it, with its own skin, eyes, nose and mouth, and no clothes. It is the "
        f"face of the {subject.name} in image 2: the same art style, rendering, age and "
        "proportions. Any part of the face already showing in image 1 stays exactly as it is. "
        "Keep the hair, head shape and skin color exactly the same." + _LOOK
    )


def figure_hair_prompt(subject: Subject) -> str:
    # Long hair is drawn from the whole figure: from the drawn head it was cut at the shoulders.
    return (
        f"Erase the face, head, ears, neck and the whole body of the {subject.name} in image 1, "
        "with everything it wears, and keep ONLY its hair, in exactly the same place, shape, full "
        "length down to its ends, volume, strands and color. Draw it like an empty wig with no "
        "head or body inside: where the face, head and body were you see the dark inside of the "
        "hair at the back, never skin or a face." + _LOOK
    )


BALD_PROMPT = (
    "Make the person in image 1 completely bald: remove all of the hair, showing a smooth bald "
    "scalp with the natural round head shape and the ears. Keep the face, eyes, eyebrows, "
    "expression, skin, body, pose and art style exactly the same. Change nothing else." + _LOOK
)
HAIR_PROMPT = (
    "Erase the face, head, ears and neck of the person in image 1 and keep ONLY the hair, in "
    "exactly the same place, shape, length, volume, strands and color. Draw it like an empty wig "
    "with no head inside: the bangs and front locks stay visible, and where the face and scalp "
    "were you see the dark inside of the hair at the back, never a face or skin." + _LOOK
)


def cleanup_prompt(subject: Subject, part: str) -> str:
    # Worn items kept hands in open sleeves and skin in cutouts in about half of the drawings; a
    # second edit of the drawn item removes them and keeps the rest (real PC tests).
    return (
        f"Image 1 shows {_a(part)} on an invisible {subject.name}. Erase every visible bit of skin "
        "and body: the hands at the ends of the sleeves, and any skin, arms, legs or feet at the "
        "neckline, shoulders, cutouts or openings. Each opening ends empty, and where skin was, "
        f"show the inside lining of the {part}. Change nothing else: keep the same shape, pose, "
        "colors and details." + _LOOK
    )


def skin_question(part: str) -> str:
    return (
        f"This is a close-up of part of {_a(part)}. Is there a human hand, fingers, face, or bare "
        "human skin in it?" + YES_NO
    )


def erase_prompt(item: str) -> str:
    # The short fix for something that should not be in a drawing: only that thing goes.
    return (
        f"Erase the {item} from image 1 completely, and fill where it was the way the rest "
        "continues. Keep everything else exactly as it is." + _LOOK
    )


def item_question(item: str) -> str:
    return f"Is there {_a(item)} anywhere in this picture?" + YES_NO


def color_question(part: str) -> str:
    return (
        f"Left: the original. Right: {_a(part)} drawn alone. Does the right {part} have the same "
        f"colors as the {part} in the original on the left?" + YES_NO
    )


def missing_question(part: str) -> str:
    return (
        f"Left: the original. Right: {_a(part)} drawn alone. Is a piece of the {part} missing or "
        "cut off on the right, compared with the left?" + YES_NO
    )


# Plural names of things that are one piece, so they are never split into "one of them".
_ONE_PIECE = frozenset(
    ["pants", "shorts", "trousers", "jeans", "leggings", "tights", "overalls", "glasses", "goggles"]
)


def singular(name: str) -> str:
    # One of a pair or set ("boots" -> "boot", "foxy ears" -> "foxy ear") for the keep-one step.
    *words, last = name.split() or [""]
    lowered = last.lower()
    if lowered in _ONE_PIECE or not lowered.endswith("s") or lowered.endswith(("ss", "us")):
        return name
    last = last[:-3] + "y" if lowered.endswith("ies") else last[:-1]
    return " ".join([*words, last])


def locate_question(part: str) -> str:
    return (
        f"Locate the {part} in this image. Answer only with its bounding box as [x1, y1, x2, y2] "
        "in 0 to 1000 coordinates."
    )


def copies_question(one: str) -> str:
    return (
        f"Does this picture show two or more copies of the same {one} (such as a left and a right "
        "one)?" + YES_NO
    )


def better_side_question(one: str) -> str:
    return (
        f"Which {one} is more complete and less hidden, the LEFT one or the RIGHT one? Answer only "
        "LEFT or RIGHT."
    )


def keep_one_prompt(one: str, side: str) -> str:
    # Erasing the other copies keeps the chosen one exactly as drawn (real PC tests: boots, ears).
    other = "left" if side == "right" else "right"
    return (
        f"Erase the {other} {one} completely and paint its place plain white. Keep only the "
        f"{side} {one}, exactly as it is: same position, size, shape, colors and details. Only one "
        f"{one} remains, on a plain white background."
    )


HAIR_QUESTION = "Is there any hair on this head?" + YES_NO
FACE_QUESTION = (
    "This is a close-up of part of a wig. Is there a human face, eye, nose, mouth or bare skin in "
    "it?" + YES_NO
)
COVERED_QUESTION = (
    "Is there a mask, hat, helmet, hood, armor, collar or clothing in this picture?" + YES_NO
)
DRESSED_QUESTION = (
    "Is this body wearing any clothes, armor, shoes, socks, hat, helmet or jewelry?" + YES_NO
)


SKIN_PROBLEM = "skin"
HAIR_PROBLEM = "hair"
COLOR_PROBLEM = "color"
MISSING_PROBLEM = "missing"
DRESSED_PROBLEM = "dressed"
COVERED_PROBLEM = "covered"
ITEM_PROBLEM = "item:"


def fix_sentence(problem: str, part: str) -> str:
    # Each problem the judge can find has one fixed sentence for the next drawing.
    if problem.startswith(ITEM_PROBLEM):
        item = problem.removeprefix(ITEM_PROBLEM)
        return f" The {item} must be erased completely and must not appear anywhere."
    return {
        COLOR_PROBLEM: f" The {part} keeps exactly the same colors as in image 1.",
        MISSING_PROBLEM: f" Draw the whole {part}, complete, with no piece missing or cut off.",
        DRESSED_PROBLEM: " Nothing may be worn: no clothes, armor, shoes, socks or jewelry.",
        COVERED_PROBLEM: (
            " Nothing may cover the face, head or neck: no mask, hat, helmet, hood, collar or "
            "clothes; the bare face shows."
        ),
    }.get(problem, "")


def _a(name: str) -> str:
    return f"an {name}" if name[:1].lower() in "aeiou" else f"a {name}"


def parse_items(text: str | None) -> list[str]:
    # A list answer from the vision model: items in lower case, without marks or articles.
    found: list[str] = []
    for raw in _LIST_SPLIT.split(text or ""):
        item = _ARTICLE.sub("", _LIST_MARK.sub("", raw).strip(" .").lower())
        if item and item not in _NOTHING and item not in found and len(item) < _MAX_NAME_LENGTH:
            found.append(item)
    return found


def parse_suggestion(text: str | None) -> Suggestion:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    subject = parse_subject(lines[0]) if lines else None
    if subject is not None:
        lines = lines[1:]
    names: list[str] = list(_ADDED[subject.kind]) if subject is not None else []
    seen = {name.lower() for name in names}
    for line in lines:
        name = _LIST_MARK.sub("", line).strip().strip(".,;:").strip()
        name = plain_name(name) if name else ""
        if not name or len(name) >= _MAX_NAME_LENGTH or name.lower() in seen:
            continue
        name = name[0].upper() + name[1:]
        if not _kept(name, subject):
            continue
        seen.add(name.lower())
        names.append(name)
    # A creature or object with nothing to take off goes to 3D whole: redrawing its "body" alone
    # only changed it (an owl came back as another owl in real PC tests).
    if (
        subject is not None
        and subject.kind is not Kind.PERSON
        and names == list(_ADDED[subject.kind])
    ):
        names = []
    return Suggestion(subject, tuple(names[:MAX_SUGGESTED]))


def _kept(name: str, subject: Subject | None) -> bool:
    role = part_role(name)
    last = name.lower().split()[-1]
    if subject is None:
        return role is Role.ITEM
    if subject.kind is Kind.OBJECT:
        return role is not Role.BODY and last not in _DETAILS
    if role is Role.HAIR:
        return True
    return role is Role.ITEM and last not in ANATOMY and last not in _DETAILS


def parse_subject(line: str) -> Subject | None:
    head, _, tail = _LIST_MARK.sub("", line).partition("|")
    word = (tail or head).strip().strip(".:").upper()
    try:
        kind = Kind(word)
    except ValueError:
        return None
    name = plain_name(head.strip().strip(".:")) if tail else ""
    if not name or len(name) >= _MAX_NAME_LENGTH or name.upper() == kind.value:
        name = {Kind.PERSON: "character", Kind.CREATURE: "creature", Kind.OBJECT: "object"}[kind]
    return Subject(name.lower(), kind)
