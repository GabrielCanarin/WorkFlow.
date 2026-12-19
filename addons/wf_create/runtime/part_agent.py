# The Parts card's loop: the vision model reads the image, the editor draws each part, the vision
# model checks every drawing against a fixed menu of problems, and each problem has one fix (a
# sentence for the next drawing, or a second edit of the drawing itself). Each part is a generator
# that yields the engine work it needs next; the scheduler runs the waiting work of all parts as
# one batch of drawings or one batch of questions, so the editor and the vision model each load
# once per step instead of once per part. The engine sits behind Tools, so the loop is tested
# without one.
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..core.part_prompts import (
    ANATOMY,
    BALD_PROMPT,
    COLOR_PROBLEM,
    COVERED_PROBLEM,
    COVERED_QUESTION,
    DRESSED_PROBLEM,
    DRESSED_QUESTION,
    FACE_QUESTION,
    HAIR_PROBLEM,
    HAIR_PROMPT,
    HAIR_QUESTION,
    ITEM_PROBLEM,
    MISSING_PROBLEM,
    SKIN_PROBLEM,
    SUBJECT_QUESTION,
    WORN_QUESTION,
    Kind,
    Role,
    Subject,
    better_side_question,
    body_prompt,
    cleanup_prompt,
    color_question,
    copies_question,
    erase_prompt,
    figure_hair_prompt,
    fix_sentence,
    head_prompt,
    item_prompt,
    item_question,
    keep_one_prompt,
    locate_question,
    missing_question,
    near_question,
    parse_items,
    parse_subject,
    part_role,
    piece_of_question,
    plain_name,
    singular,
    skin_question,
    uncover_prompt,
    worn_question,
)
from ..core.parts_graph import CHECK_SIZE, ITEM_SIZE, PART_SIZE, Question
from ..core.zoom import Region, close_up, reaches_below

ROUNDS = 3
MAX_ERASED = 10
_BOX_TOKENS = 40
# Room around a part in its close-up. The head's stays tight: with the shoulders in it, a masked
# boy's head came back with a suit (real PC test).
_ITEM_MARGIN = 1.6
_HEAD_MARGIN = 1.4
# Hair this many times as tall as the head counts as long.
_LONG_HAIR = 2.0
_ASKED_ITEMS = 8
# The judge's close-ups: a 3 x 3 grid of overlapping squares over the framed drawing.
_TILE = 400
_STEP = 280
TILES = tuple((x * _STEP, y * _STEP, _TILE, _TILE) for y in range(3) for x in range(3))
_TOP = (0, 0, CHECK_SIZE, 380)


class Tools(Protocol):
    def reference(self) -> Path: ...

    def mannequin(self) -> Path: ...

    # One result per request, in order: each drawing's images, each picture's answers.
    def edit(self, edits: Sequence["Edit"]) -> list[list[Path]]: ...

    def ask(self, asks: Sequence["Ask"]) -> list[list[str]]: ...


@dataclass(frozen=True)
class Edit:
    image: Path
    prompt: str
    count: int
    seed: int
    label: str
    second: Path | None = None
    size: int = PART_SIZE
    region: Region | None = None


@dataclass(frozen=True)
class Ask:
    image: Path
    questions: tuple[Question, ...]
    framed: bool


@dataclass(frozen=True)
class Wait:
    # Another task's result, such as the head that both the bald head and the hair start from.
    task: str


Request = list[Edit] | list[Ask] | Wait
Task = Generator[Request, object, list[Path]]


@dataclass(frozen=True)
class Plan:
    erase: tuple[str, ...]
    worn: bool
    region: Region | None = None


def yes(answer: str) -> bool:
    return answer.strip().upper().startswith("YES")


def read_subject(tools: Tools, given: Subject | None) -> tuple[Subject, list[str]]:
    # The subject (unless the card knows it) and everything it wears, in one question batch.
    questions = [Question(WORN_QUESTION, tokens=90)]
    if given is None:
        questions.insert(0, Question(SUBJECT_QUESTION, tokens=24))
    (answers,) = tools.ask([Ask(tools.reference(), tuple(questions), framed=False)])
    subject = given or parse_subject(answers[0]) or Subject("character", Kind.PERSON)
    seen = parse_items(answers[-1]) if subject.kind is not Kind.OBJECT else []
    return subject, seen


def plan_item(
    reference: Path, subject: Subject, part: str, seen: Sequence[str], known: Sequence[str]
) -> Generator[Request, object, Plan]:
    # What to erase: everything worn or held, what touches the part and the card's other rows,
    # less anatomy and anything the vision model calls a piece of the part itself (the armor's
    # breastplate, the dress's belt).
    ((near, worn, box),) = yield [
        Ask(
            reference,
            (
                Question(near_question(part), tokens=60),
                Question(worn_question(part)),
                Question(locate_question(part), tokens=_BOX_TOKENS),
            ),
            False,
        )
    ]
    words = set(part.lower().split())
    others = [name.lower() for name in known if part_role(name) is Role.ITEM]
    candidates: list[str] = []
    for item in [*seen, *parse_items(near), *others]:
        if item.split()[-1] in ANATOMY or words & set(item.split()) or item in candidates:
            continue
        candidates.append(item)
    candidates = candidates[:MAX_ERASED]
    if candidates:
        (answers,) = yield [
            Ask(
                reference,
                tuple(Question(piece_of_question(item, part)) for item in candidates),
                False,
            )
        ]
        candidates = [
            item for item, answer in zip(candidates, answers, strict=True) if not yes(answer)
        ]
    # Wings and tails are grown, whatever the vision model says: drawn as worn, an angel's white
    # wings came back dark from the "dark inside lining" sentence (real PC test).
    grown = part.lower().split()[-1] in ANATOMY
    wearable = subject.kind is not Kind.OBJECT and yes(worn) and not grown
    return Plan(tuple(candidates), wearable, close_up(box, PART_SIZE, _ITEM_MARGIN))


@dataclass(frozen=True)
class Judge:
    questions: tuple[Question, ...]
    tags: tuple[str, ...]
    # Tags whose question asks if something is right (the same colors) rather than wrong.
    flipped: frozenset[str] = frozenset()

    def ask(self, image: Path) -> Ask:
        return Ask(image, self.questions, framed=True)

    def problems(self, answers: Sequence[str]) -> tuple[str, ...]:
        found: list[str] = []
        for tag, answer in zip(self.tags, answers, strict=True):
            if yes(answer) != (tag in self.flipped) and tag not in found:
                found.append(tag)
        return tuple(found)


def item_judge(plan: Plan, part: str) -> Judge:
    questions = [Question(skin_question(part), tile) for tile in TILES] if plan.worn else []
    tags = [SKIN_PROBLEM] * len(questions)
    for item in plan.erase[:_ASKED_ITEMS]:
        questions.append(Question(item_question(item)))
        tags.append(ITEM_PROBLEM + item)
    questions += [
        Question(color_question(part), paired=True),
        Question(missing_question(part), paired=True),
    ]
    tags += [COLOR_PROBLEM, MISSING_PROBLEM]
    return Judge(tuple(questions), tuple(tags), frozenset({COLOR_PROBLEM}))


def score(problems: Sequence[str]) -> int:
    weights = {SKIN_PROBLEM: 3, HAIR_PROBLEM: 3}
    return sum(weights.get(p, 2 if p.startswith(ITEM_PROBLEM) else 1) for p in problems)


Repair = Callable[[Path, int], Edit]


@dataclass(frozen=True)
class Attempt:
    # How to draw: count and round give the images; the fixes are the sentences learned so far.
    draw: Callable[[int, int, str], Edit]
    judge: Judge | None
    part: str
    # A problem fixed by editing the drawing itself (skin, hair), with the edit that fixes it.
    repairs: dict[str, Repair] = field(default_factory=dict)


def best_of(attempt: Attempt, count: int) -> Generator[Request, object, list[Path]]:
    # Draws count images, then draws again only the ones the judge failed, with the fixes for what
    # it found, keeping whichever drawing of each slot has the fewest problems.
    (drawn,) = yield [attempt.draw(count, 0, "")]
    slots = yield from _checked(attempt, drawn)
    for round_ in range(1, ROUNDS):
        failed = [index for index, (_, problems) in enumerate(slots) if problems]
        if not failed:
            break
        found = {p for index in failed for p in slots[index][1] if p not in attempt.repairs}
        fixes = "".join(sorted(fix_sentence(p, attempt.part) for p in found))
        (again_drawn,) = yield [attempt.draw(len(failed), round_, fixes)]
        again = yield from _checked(attempt, again_drawn)
        for index, trial in zip(failed, again, strict=False):
            if score(trial[1]) < score(slots[index][1]):
                slots[index] = trial
    return [image for image, _ in slots]


def one_each(
    part: str, images: list[Path], seed: int, size: int
) -> Generator[Request, object, list[Path]]:
    # An item drawn as a pair or set (boots, ears, wings) comes back as one: the vision model
    # picks the more complete copy and the editor erases the others.
    one = singular(part)
    questions = (Question(copies_question(one)), Question(better_side_question(one), tokens=4))
    answers = yield [Ask(image, questions, framed=False) for image in images]
    pairs = [
        (index, "right" if "RIGHT" in said[1].upper() else "left")
        for index, said in enumerate(answers)
        if yes(said[0])
    ]
    if not pairs:
        return images
    kept = yield [
        Edit(
            images[index],
            keep_one_prompt(one, side),
            1,
            seed + index,
            f"Keeping one {one}",
            size=size,
        )
        for index, side in pairs
    ]
    result = list(images)
    for (index, _), drawn in zip(pairs, kept, strict=True):
        result[index] = drawn[0]
    return result


def _checked(
    attempt: Attempt, images: list[Path]
) -> Generator[Request, object, list[tuple[Path, tuple[str, ...]]]]:
    judge = attempt.judge
    if judge is None:
        return [(image, ()) for image in images]
    answers = yield [judge.ask(image) for image in images]
    checked = [(image, judge.problems(said)) for image, said in zip(images, answers, strict=True)]
    for problem, repair in attempt.repairs.items():
        broken = [index for index, (_, problems) in enumerate(checked) if problem in problems]
        if not broken:
            continue
        fixed = yield [repair(checked[index][0], index) for index in broken]
        fixed_images = [images[0] for images in fixed]
        fixed_answers = yield [judge.ask(image) for image in fixed_images]
        for index, image, said in zip(broken, fixed_images, fixed_answers, strict=True):
            problems = judge.problems(said)
            if score(problems) < score(checked[index][1]):
                checked[index] = (image, problems)
    return checked


HEAD_TASK = "head with hair"


def part_key(name: str, index: int) -> str:
    # Two rows may share a name; the index keeps their tasks apart.
    return f"{name}#{index}"


class Drawer:
    # One Parts run: the subject and its worn list are read once, the head once for head and hair.
    def __init__(
        self, tools: Tools, subject: Subject | None, known: Sequence[str], seed: int
    ) -> None:
        self.tools = tools
        self.reference = tools.reference()
        self.subject, self.seen = read_subject(tools, subject)
        self.known = tuple(known)
        self.seed = seed

    def tasks(self, names: Sequence[str], count: int) -> dict[str, Task]:
        # One task per part, keyed by part_key, plus the shared head when head or hair is asked.
        roles = [part_role(name) for name in names]
        living = self.subject.kind is not Kind.OBJECT
        tasks: dict[str, Task] = {}
        if living and {Role.HEAD, Role.HAIR} & set(roles):
            tasks[HEAD_TASK] = self._head_with_hair(self.seed + 70)
        for index, (name, role) in enumerate(zip(names, roles, strict=True)):
            part = plain_name(name)
            seed = self.seed + 100 * index
            if living and role is Role.HEAD:
                tasks[part_key(name, index)] = self._from_head(
                    part, BALD_PROMPT, _bald_judge(), seed, count
                )
            elif living and role is Role.HAIR:
                tasks[part_key(name, index)] = self._hair(part, seed, count)
            elif role is Role.BODY:
                tasks[part_key(name, index)] = best_of(self._body(part, seed), count)
            else:
                tasks[part_key(name, index)] = self._item(part, seed, count)
        return tasks

    def _draws(  # noqa: PLR0913 - one drawing: picture, prompt, seed, part, mannequin, size
        self,
        image: Path,
        prompt: str,
        seed: int,
        part: str,
        *,
        second: Path | None = None,
        size: int = PART_SIZE,
        region: Region | None = None,
    ) -> Callable[[int, int, str], Edit]:
        def draw(count: int, round_: int, fixes: str) -> Edit:
            label = f"Drawing the {part}"
            seed_ = seed + 13 * round_
            return Edit(image, prompt + fixes, count, seed_, label, second, size, region)

        return draw

    def _edit_one(
        self,
        prompt: str,
        seed: int,
        part: str,
        size: int = PART_SIZE,
        second: Path | None = None,
    ) -> Repair:
        def repair(image: Path, number: int) -> Edit:
            label = f"Cleaning the {part}"
            return Edit(image, prompt, 1, seed + number, label, second, size)

        return repair

    def _erasers(
        self, names: Sequence[str], part: str, seed: int, size: int = PART_SIZE
    ) -> dict[str, Repair]:
        # The judge found another row's thing in the drawing: a short edit erases just that,
        # which keeps the rest of a good drawing instead of drawing it all again.
        return {
            ITEM_PROBLEM + name: self._edit_one(erase_prompt(name), seed + 60, part, size)
            for name in names
        }

    def _item(self, part: str, seed: int, count: int) -> Task:
        plan = yield from plan_item(self.reference, self.subject, part, self.seen, self.known)
        prompt = item_prompt(self.subject, part, plan.erase, plan.worn)
        repairs: dict[str, Repair] = {}
        if plan.worn:
            cleanup = cleanup_prompt(self.subject, part)
            repairs[SKIN_PROBLEM] = self._edit_one(cleanup, seed + 50, part, ITEM_SIZE)
        repairs |= self._erasers(plan.erase[:_ASKED_ITEMS], part, seed, ITEM_SIZE)
        attempt = Attempt(
            self._draws(self.reference, prompt, seed, part, size=ITEM_SIZE, region=plan.region),
            item_judge(plan, part),
            part,
            repairs,
        )
        images = yield from best_of(attempt, count)
        return (yield from one_each(part, images, seed + 70, ITEM_SIZE))

    def _body(self, part: str, seed: int) -> Attempt:
        if self.subject.kind is Kind.OBJECT:
            pieces = tuple(name.lower() for name in self.known if part_role(name) is Role.ITEM)
            asked = pieces[:_ASKED_ITEMS]
            judge = (
                Judge(
                    tuple(Question(item_question(item)) for item in asked),
                    tuple(ITEM_PROBLEM + item for item in asked),
                )
                if asked
                else None
            )
            prompt = body_prompt(self.subject, pieces)
            erasers = self._erasers(asked, part, seed)
            return Attempt(self._draws(self.reference, prompt, seed, part), judge, part, erasers)
        # Every item row comes off, even one the worn list missed or counts as anatomy: an angel
        # kept her wings and a boy his mask otherwise (real PC tests).
        listed = tuple(name.lower() for name in self.known if part_role(name) is Role.ITEM)
        # A hair row is its own part, so the body loses it even on a creature (a long-haired demon
        # kept hair to its feet otherwise, real PC test).
        hair = any(part_role(name) is Role.HAIR for name in self.known)
        erase = tuple(dict.fromkeys([*listed, *self.seen, *(["all of its hair"] if hair else [])]))
        erase = erase[:MAX_ERASED]
        prompt = body_prompt(self.subject, erase)
        asked = listed[:_ASKED_ITEMS]
        questions = [Question(DRESSED_QUESTION), *(Question(item_question(n)) for n in asked)]
        tags = [DRESSED_PROBLEM, *(ITEM_PROBLEM + n for n in asked)]
        repairs = self._erasers(asked, part, seed)
        second = None
        if self.subject.kind is Kind.PERSON:
            # The mannequin shapes a person's body (real PC tests).
            second = self.tools.mannequin()
        if self.subject.kind is Kind.PERSON or hair:
            # The bald edit takes off the hair the editor keeps on the body. The whole picture is
            # asked: hair down to the feet stayed on a body checked only at the top.
            questions.append(Question(HAIR_QUESTION))
            tags.append(HAIR_PROBLEM)
            repairs[HAIR_PROBLEM] = self._edit_one(BALD_PROMPT, seed + 50, part)
        judge = Judge(tuple(questions), tuple(tags))
        return Attempt(
            self._draws(self.reference, prompt, seed, part, second=second), judge, part, repairs
        )

    def _head_with_hair(self, seed: int) -> Task:
        # Every item row is asked about too, and erased alone if the head still shows it.
        listed = [name.lower() for name in self.known if part_role(name) is Role.ITEM]
        asked = listed[:_ASKED_ITEMS]
        judge = Judge(
            (Question(COVERED_QUESTION), *(Question(item_question(n)) for n in asked)),
            (COVERED_PROBLEM, *(ITEM_PROBLEM + n for n in asked)),
        )
        prompt = head_prompt(self.subject)
        located = Question(locate_question("head"), tokens=_BOX_TOKENS)
        ((box,),) = yield [Ask(self.reference, (located,), False)]
        region = close_up(box, PART_SIZE, _HEAD_MARGIN)
        fix = self._edit_one(uncover_prompt(self.subject), seed + 50, "head", second=self.reference)
        uncover = {COVERED_PROBLEM: fix, **self._erasers(asked, "head", seed)}
        attempt = Attempt(
            self._draws(self.reference, prompt, seed, "head", region=region), judge, "head", uncover
        )
        return (yield from best_of(attempt, 1))

    def _hair(self, part: str, seed: int, count: int) -> Task:
        # Hair much longer than the head is drawn from a close-up of all of it; drawn from the
        # head it came out cut at the shoulders (real PC test). Shorter hair comes from the head.
        boxes = (Question(locate_question(name), tokens=_BOX_TOKENS) for name in ("hair", "head"))
        ((hair, head),) = yield [Ask(self.reference, tuple(boxes), False)]
        if not reaches_below(hair, head, _LONG_HAIR):
            return (yield from self._from_head(part, HAIR_PROMPT, _hair_judge(), seed, count))
        region = close_up(hair, PART_SIZE, _ITEM_MARGIN)
        prompt = figure_hair_prompt(self.subject)
        draws = self._draws(self.reference, prompt, seed, part, region=region)
        return (yield from best_of(Attempt(draws, _hair_judge(), part), count))

    def _from_head(self, part: str, prompt: str, judge: Judge, seed: int, count: int) -> Task:
        (head,) = yield Wait(HEAD_TASK)
        return (
            yield from best_of(Attempt(self._draws(head, prompt, seed, part), judge, part), count)
        )


def _bald_judge() -> Judge:
    return Judge((Question(HAIR_QUESTION, _TOP),), (HAIR_PROBLEM,))


def _hair_judge() -> Judge:
    questions = tuple(Question(FACE_QUESTION, tile) for tile in TILES)
    return Judge(questions, (SKIN_PROBLEM,) * len(questions))


# The number of batches run so far and what the next one does.
Progress = Callable[[int, str], None]


def run_tasks(tools: Tools, tasks: dict[str, Task], progress: Progress) -> dict[str, list[Path]]:
    # Steps every task to its next request, then runs all waiting requests of one kind together.
    # It keeps to the same kind (and so the same loaded model) while any task still wants it.
    done: dict[str, list[Path]] = {}
    waiting: dict[str, Request] = {}
    for name, task in tasks.items():
        _advance(name, task, None, waiting, done)
    kind: type = Ask
    batches = 0
    while waiting:
        _resolve_waits(tasks, waiting, done)
        ready = {name: request for name, request in waiting.items() if isinstance(request, list)}
        if not ready:
            raise RuntimeError("The parts are waiting on each other.")
        if not any(isinstance(request[0], kind) for request in ready.values()):
            kind = Edit if kind is Ask else Ask
        batch = {name: request for name, request in ready.items() if isinstance(request[0], kind)}
        flat = [item for request in batch.values() for item in request]
        verb = "Drawing" if kind is Edit else "Checking"
        batches += 1
        progress(batches, f"{verb} the {_names(batch)}")
        results = tools.edit(flat) if kind is Edit else tools.ask(flat)
        start = 0
        for name, request in batch.items():
            answer = results[start : start + len(request)]
            start += len(request)
            _advance(name, tasks[name], answer, waiting, done)
    return done


def _resolve_waits(
    tasks: dict[str, Task], waiting: dict[str, Request], done: dict[str, list[Path]]
) -> None:
    for name, request in list(waiting.items()):
        if isinstance(request, Wait) and request.task in done:
            _advance(name, tasks[name], done[request.task], waiting, done)


def _advance(
    name: str,
    task: Task,
    answer: object,
    waiting: dict[str, Request],
    done: dict[str, list[Path]],
) -> None:
    try:
        waiting[name] = task.send(answer)
    except StopIteration as stop:
        waiting.pop(name, None)
        done[name] = stop.value


def _names(batch: dict[str, Request]) -> str:
    names = [name.rpartition("#")[0] for name in batch if name != HEAD_TASK] or ["head"]
    return ", ".join(dict.fromkeys(names))
