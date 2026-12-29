"""vllm-sr MOBIUS-1 (Flash; Apache-2.0): Qwen3.5 that reads the state once for all its questions, with a block of
middle layers read twice, scored by a 255-way code readout.

A reimplementation of vllm-sr's remote code (modeling_mobius.py, mobius_network.py, mobius_prompt.py and
mobius_request.py, decision_config.json "format_id": "d4-code-readout-v1", "layout": "mobius-qwen/1"), checked token
for token against it:

- the state is one block of tokens: Qwen's chat template around the fixed system prompt and the user turn "Questions
  in this request:\\n1. <instructions>\\n2. ...\\n\\nState:\\n<state>", the list only for at most 64 questions (and only
  while the longest prompt stays within 65,536 tokens); it ends with the last token wholly in the state's text, and
  the tokens after it (the blank line, or the token that joins the state's end to it) open every question;
- every question is a block behind the state: "Question:\\n<instructions>\\n\\nOptions:\\n<code>: <option>...\\n\\n
  Reply with only the code of the best option." and the template's end of the turn, with thinking off. A noul shows
  "false" then "true", a choice its keys with descriptions, a score its levels. Each run of text between the
  template's control tokens is read by tokenizer.json as it stands, without its added tokens, so text never holds a
  control token;
- the state reads itself both ways, and each question reads the state and itself both ways, never another question
  (Backbone.block); the Gated DeltaNet layers run causally, every question from where the state ends;
- layers 4 to 15 are read twice, in three blocks of four (decision_config.json "recurrence"): each lap moves the
  residual half way to the block's output, in fp32 (`arch.common.Recurrence`), and each lap of a layer keeps a cache
  of its own;
- the answer is read at a question's last token: the final hidden state times the readout [255, hidden] in fp32, the
  codes past the option count left out, divided by the temperature for its type (and for a choice, its band of option
  counts), softmax. A choice's confidence is how far its top probability is from even, (p - 1/n) / (1 - 1/n); a
  score's is one less the probability mass's distance from the top level over an even spread's;
- a set is one noul for each option ("<ask>\\n\\nOption to judge: <option>\\nIs this option part of the answer?"),
  answered as the creator's server does: each option's answer under "<set>.<option>", the options over the threshold
  (0.5 by default) in "sets", and the threshold in "thresholds".

Images, videos and PDFs (media/mobius.py) go where the state places them, as `<image:N>` and `<video:N>`, or in front
of a string state, each replaced in its text by what stands for it ("[image 1]", a video's line, a PDF's text layer).
Every picture shown, the frames and pages too, is read in front of the user turn's text as
"<|vision_start|>" + one row per 32 x 32 pixels + "<|vision_end|>", in the order of its uses, by the checkpoint's
Qwen3.5 vision tower (vision/model.safetensors, media/qwen.QwenVision), and placed by Qwen's multimodal positions.

The six extensions (adapters/mobius_extensions.py, from the checkpoint's extensions/) answer extract, span, verify,
relation, box and track questions, each read as its code reads it:

- a text type's questions read the state's text alone (each picture's label in its place, never the pictures): span
  and extract read it once more with their adapter in every layer, the core's list of questions left out; verify and
  relation go on from the core's read of it, with what stands between it and their questions (verify's part once
  more, relation's types with their codes) read once with the adapter, and their questions behind that;
- a box's question goes on from the core's read of the pictures, "top:", "bottom:", "left:" and "right:" read at
  their colons, each over 128 codes;
- a track reads its video's frames anew, 2 or 4 a second, in windows of 32: each window is a state of its own, each
  moment (two frames, one picture of the tower) after its time ("<0.5 seconds>"), with the rest of the state's text
  behind; the question asks, for every moment, "visible:" (2 codes) and the four edges. A box at a moment of a video
  is read the same way, in the one window that holds it, at its nearest moment;
- what the pointer reads is one token of each of the text's words, in the read of the text the extension's questions
  go on from (`mobius_typed.Words`), and a place it finds is given in the caller's own string (`media.mobius.
  StateText`). A response holds the spans of span and verify questions in "spans", and the thresholds in
  "thresholds", as the creator's server gives them.

The input tokens count each block read once and every question's block, as the creator's usage does. A question
that asks for the full input gets "input_coverage": "complete", since nothing is ever cut: a request longer than the
model reads is refused. The creator's code refuses a request with no state and a score of more than 10 levels, and
so does ippon. One extension: a choice given as a list of labels is accepted (the creator's code takes only a map)
and shown as the map of those labels without descriptions.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from ..adapter import AdapterBase, FormatBase, Hidden, LoadContext, Loaded, Rendering
from ..arch import qwen35
from ..arch.base import Backbone
from ..arch.common import Recurrence, expand, media_digest, media_id
from ..errors import ContextTooLong, InvalidRequest, UnsupportedModel
from ..media.mobius import (
    PAIR,
    SIDE,
    Decoded,
    Placed,
    Visual,
    frames_at,
    moment,
    picture,
    place,
    track_times,
    windows,
)
from ..media.mobius import part as medium_part
from ..media.paths import encoder_loader
from ..media.qwen import ImageConfig, QwenImages, QwenVision, VisionConfig
from ..model_dir import API_VERSION, ModelDir
from ..plan import Prompt, Readout
from ..readout import CodeReadout
from ..schema import ANCHOR, Question, QuestionType, Request, as_text, false_first
from ..tokenizer import Tokenizer
from .d3 import NOUL_DESCRIPTIONS, SYSTEM_PROMPT
from .mobius_extensions import BINS, CODES, EDGES, EXTENSIONS, MOMENT, TEXT, Extension, Heads
from .mobius_typed import Words, in_part

FORMAT_ID = "d4-code-readout-v1"
LAYOUT = "mobius-qwen/1"
REPLY = "Reply with only the code of the best option."
LISTED = "Questions in this request:"
ASK = "Choose the best matching option."
SET_ASK = "Select every option that applies."
SET = "{ask}\n\nOption to judge: {option}\nIs this option part of the answer?"
POSITIONS = 65_536  # the state with its longest question (mobius_request.py)
TOKENS = 524_288  # the state with all of them
MAX_LEVELS = 10  # a score's (mobius_media.py)
SIZES = (("2", 2), ("3-4", 4), ("5-9", 9), ("10+", math.inf))  # the option counts a choice's temperatures are for
THRESHOLD = 0.5  # a set's, when the question names none
CORE = ("noul", "choice", "score", "set")  # the types the core answers; the rest are the extensions'
VIDEO_LINE = re.compile(r"Video: images \d+ to \d+ are its frames in order, [0-9.]+ per second, from \d+:\d\d\.\d\d\.")
PARTS = ("extension.json", "heads.safetensors", "adapter.safetensors")  # an extension's files
EDGE_NAMES = ("top", "bottom", "left", "right")


class Control(str):
    """A control token of the chat template: added by its id, never found in a text."""


START, END, THINK, THOUGHT = Control("<|im_start|>"), Control("<|im_end|>"), Control("<think>"), Control("</think>")
LOOK, LOOKED, IMAGE = Control("<|vision_start|>"), Control("<|vision_end|>"), Control("<|image_pad|>")
VIDEO = Control("<|video_pad|>")
VISION = "vision/model.safetensors"  # the vision tower, beside the text model's weights
ANSWER = (END, "\n", START, "assistant\n", THINK, "\n\n", THOUGHT, "\n\n")


@dataclass(frozen=True)
class Asked:
    """One question as the prompt shows it: a core question, or one option of a set as its noul."""

    id: str  # the request's question it answers
    kind: str  # "noul", "choice" or "score"
    instructions: str
    options: tuple[str, ...]  # the options' texts, in the order of their codes


@dataclass(frozen=True)
class State:
    ids: tuple[int, ...]
    lead: tuple[int, ...]  # opens every question's block
    body: str = ""  # the state's text
    rows: tuple[int, ...] = ()  # the tokens wholly in it, among the state's
    chars: tuple[tuple[int, int], ...] = ()  # the characters of `body` each of those holds


@dataclass(frozen=True)
class Extended:
    """An extension's question as its prompts ask it."""

    extension: Extension
    question: Mapping[str, Any]  # in the creator's form, with what the state's roles say about it
    counts: tuple[int, ...]  # each row it is answered at: how many codes it is read over
    words: Words | None = None  # the text's words the pointer reads, at the readouts named `group`
    group: str = ""
    state: Any = None  # the state as the text shows it
    locate: Callable[[int, int], dict[str, Any] | None] | None = None
    times: tuple[float, ...] = ()  # a track's moments, in seconds


@dataclass(frozen=True)
class Asks:
    """What a request's prompts ask: the core's questions, and the extensions'."""

    core: tuple[Asked, ...]
    extended: Mapping[str, Extended] = field(default_factory=dict)


def asked(q: Question) -> list[Asked]:
    """What a question asks, in the creator's words (mobius_prompt.options, mobius_request.members)."""
    if q.type == "set":
        ask = as_text(q.instructions) if q.instructions else SET_ASK
        return [
            Asked(
                q.id,
                "noul",
                SET.format(ask=ask, option=key if d is None else f"{key}: {as_text(d)}"),
                NOUL_DESCRIPTIONS,
            )
            for key, d in q.criteria
        ]
    instructions = as_text(q.instructions) if q.instructions else ASK
    if q.type == "noul":
        given = dict(q.criteria)
        words = tuple(as_text(given.get(k) or d) for k, d in zip(("false", "true"), NOUL_DESCRIPTIONS, strict=True))
        return [Asked(q.id, "noul", instructions, words)]
    if q.type == "score":
        return [Asked(q.id, "score", instructions, tuple(as_text(level) for _, level in q.criteria))]
    return [Asked(q.id, "choice", instructions, tuple(k if d is None else f"{k}: {as_text(d)}" for k, d in q.criteria))]


def creators(q: Question) -> dict[str, Any]:
    """An extension's question in the creator's form (mobius_media.FIELDS)."""
    out: dict[str, Any] = {"type": q.type}
    if q.instructions is not None:
        out["instructions"] = q.instructions
    if q.type == "span":
        out["criteria"] = dict(q.criteria)
    named = {"value": q.value, "locale": q.locale, "head": q.head, "tail": q.tail, "at": q.at, "rate": q.rate}
    out |= {k: v for k, v in named.items() if v is not None}
    if q.over:
        out["over"] = list(q.over)
    if q.threshold is not None:
        out["threshold"] = q.threshold
    return out


def inside(
    places: Sequence[tuple[int, int]], start: int, end: int
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """The tokens wholly between two characters, and the characters from `start` each holds (mobius_prompt.inside)."""
    found = [(row, (a - start, b - start)) for row, (a, b) in enumerate(places) if start <= a < b <= end]
    return tuple(row for row, _ in found), tuple(chars for _, chars in found)


def listing(questions: Sequence[Asked]) -> str:
    """The list of a request's questions in front of its state (mobius_prompt.listing)."""
    lines = [f"{n}. {q.instructions}" for n, q in enumerate(questions, 1)]
    return "\n".join([LISTED, *lines]) + "\n\n" if lines else ""


@dataclass
class MobiusFormat(FormatBase):
    tokenizer: Tokenizer  # tokenizer.json without its added tokens: what a caller's text is read with
    control: Mapping[str, int]  # the template's control tokens' ids
    readout: CodeReadout
    temperatures: Any  # decision_config.json's "temperature": a number, or one by type (and a choice's by option count)
    most_listed: int  # the most questions listed in front of the state
    images: QwenImages | None = None  # the vision tower; None for a load without vision/
    enlarge: int = 0  # decision_config.json's image_min_pixels: the area a small image or page is enlarged toward
    zoom: float = 2.5  # its image_max_zoom: by at most this much a side
    extensions: Mapping[str, Extension] = field(default_factory=dict)  # by the type each answers
    ready: Callable[[Extension], Heads] | None = None  # an extension's heads, its adapter put in the backbone
    decoded: Decoded = field(default_factory=Decoded)  # media decoded before, for a medium sent again

    @classmethod
    def of(cls, tokenizer: Path, config: Mapping[str, Any], readout: CodeReadout) -> MobiusFormat:
        """The format of a checkpoint's tokenizer.json, read as it stands (as the creator's code reads it), and its
        decision_config.json."""
        whole = Tokenizer.from_file(tokenizer)
        control = {t.content: i for i, t in whole.backend.get_added_tokens_decoder().items()}
        missing = {START, END, THINK, THOUGHT, LOOK, LOOKED, IMAGE, VIDEO} - set(control)
        if missing:
            raise UnsupportedModel(f"{tokenizer}: no {sorted(missing)[0]} token")
        most = int((config.get("question_list") or {}).get("most", 128))
        enlarge, zoom = int(config.get("image_min_pixels") or 0), float(config.get("image_max_zoom") or 2.5)
        return cls(whole.without_added(), control, readout, config.get("temperature"), most, None, enlarge, zoom)

    @property
    def typed(self) -> frozenset[str]:
        return frozenset({"set", *self.extensions})

    @property
    def media(self) -> frozenset[str]:
        return frozenset({"images", "videos", "pdfs"}) if self.images is not None else frozenset()

    @property
    def anchors(self) -> frozenset[str]:
        return frozenset({"images", "videos"}) if self.images is not None else frozenset()

    def encode_media(self, renderings: Sequence[Rendering]) -> dict[int, mx.array]:
        """Every picture's rows through the vision tower, by digest."""
        if self.images is None:
            return {}
        return self.images.encode_pixels({d: px for r in renderings for d, px in r.pixels.items()})

    def pictures(self, visuals: Sequence[Visual]) -> tuple[list[tuple[int, ...]], dict[int, Any]]:
        """Each picture's placeholder rows, in order, and its pixels at the size the tower reads it, by digest."""
        rows, pixels = [], {}
        for visual in visuals:
            resized = picture(visual, self.enlarge, self.zoom)
            digest = media_digest(visual.sha256)
            pixels[digest] = resized
            count = (resized.shape[0] // SIDE) * (resized.shape[1] // SIDE)
            rows.append(tuple(media_id(digest, row) for row in range(count)))
        return rows, pixels

    def most_options(self, kind: QuestionType) -> int | None:
        return MAX_LEVELS if kind == "score" else len(self.readout.codes)

    def read(self, prompts: Sequence[Sequence[str]]) -> list[list[int]]:
        """Each prompt's tokens: its control tokens by id, each run of text between them read on its own."""
        return [ids for ids, _ in self.placed(prompts)]

    def placed(self, prompts: Sequence[Sequence[str]]) -> list[tuple[list[int], list[tuple[int, int]]]]:
        """Each prompt's tokens and the characters of its parts, joined, each holds (mobius_prompt.Prompt.read)."""
        runs: list[str] = []
        plans: list[list[tuple[int, str | None]]] = []
        for parts in prompts:
            plan: list[tuple[int, str | None]] = []
            text, at = "", 0
            for part in [*parts, None]:
                if part is not None and not isinstance(part, Control):
                    text += part
                    continue
                if text:
                    plan.append((at, None))
                    runs.append(text)
                    at, text = at + len(text), ""
                if part is not None:
                    plan.append((at, part))
                    at += len(part)
            plans.append(plan)
        encoded = iter(self.tokenizer.encode_offsets(runs))
        out = []
        for plan in plans:
            ids: list[int] = []
            places: list[tuple[int, int]] = []
            for at, part in plan:
                if part is not None:
                    ids.append(self.control[part])
                    places.append((at, at + len(part)))
                else:
                    found, offsets = next(encoded)
                    ids += found
                    places += [(at + a, at + b) for a, b in offsets]
            out.append((ids, places))
        return out

    def state(
        self,
        state: Any,
        listed: Sequence[Asked],
        pictures: Sequence[tuple[int, ...]] = (),
        moments: Sequence[tuple[float, tuple[int, ...]]] = (),
    ) -> State:
        """The state's tokens and those that open every question (mobius_prompt.Prompt.state): the pictures' rows
        after "user\n", each between its vision start and end, or a video's moments, each after its time; the state
        ends with the last token wholly within its text. Its rows and chars are its text's tokens."""
        body = "(empty)" if state is None or state == "" else as_text(state)
        user = f"{listing(listed)}State:\n{body}\n\n"
        system = [START, f"system\n{SYSTEM_PROMPT}", END, "\n", START]
        looks: list[str]
        if pictures:  # "user\n" is a run of text of its own, between the turn's start and the first picture
            looks = [part for _ in pictures for part in (LOOK, IMAGE, LOOKED)]
            head = expand(self.read([[*system, "user\n", *looks]])[0], self.control[IMAGE], pictures)
        elif moments:
            looks = [p for time, _ in moments for p in (f"<{time:.1f} seconds>", LOOK, VIDEO, LOOKED)]
            head = expand(self.read([[*system, "user\n", *looks]])[0], self.control[VIDEO], [r for _, r in moments])
        else:
            head, user = self.read([system])[0], "user\n" + user
        ((ids, offsets),) = self.tokenizer.encode_offsets([user])
        end = len(user) - 2
        cut = next((i for i, (_, stop) in enumerate(offsets) if stop > end), len(ids))
        rows, chars = inside(offsets[:cut], end - len(body), end)
        return State(tuple(head + ids[:cut]), tuple(ids[cut:]), body, tuple(len(head) + r for r in rows), chars)

    def types(self, options: Sequence[str], pairs: Sequence[str]) -> tuple[list[int], list[list[int]]]:
        """Relation's types with their codes, read once between the state and its questions, and for each pair of
        entities a question that names only the two (mobius_prompt.Prompt.types)."""
        lines = [f"{c}: {t}" for c, t in zip(self.readout.codes, options, strict=False)]
        between = ["\n".join(["Relation types, with their codes:", *lines]) + "\n\n"]
        ids, *asked = self.read([between, *([f"Question:\n{pair}\n\n{REPLY}", *ANSWER] for pair in pairs)])
        return ids, asked

    def once_more(self, part: str, text: str) -> State:
        """One part of an object state once more, for the question whether the rest supports it
        (mobius_prompt.Prompt.again)."""
        title = f"The {part} again:\n"
        ((ids, places),) = self.placed([[f"{title}{text}\n\n"]])
        rows, chars = inside(places, len(title), len(title) + len(text))
        return State(tuple(ids), (), text, rows, chars)

    def boxes(self, targets: Sequence[Any]) -> list[tuple[list[int], list[int]]]:
        """Each box question's tokens, and the four at which its edges are read (mobius_prompt.Prompt.boxes)."""
        first, last = self.readout.codes[0], self.readout.codes[BINS - 1]
        ends = "\n".join(f"{edge}:" for edge in EDGE_NAMES)
        reply = (
            f"Find the target. Give its top, bottom, left and right edges, each as a code on a {BINS}-step scale "
            f"across the image: {first} is the top or left side, {last} the bottom or right side."
        )
        prompts = [
            [
                "\n".join(["Question:", as_text(target), "", "Box:", reply, "", "Reply with the edge codes."]),
                *ANSWER,
                ends,
            ]
            for target in targets
        ]
        return [
            (ids, colons(places, prompt)) for (ids, places), prompt in zip(self.placed(prompts), prompts, strict=True)
        ]

    def blocks(self, questions: Sequence[Asked]) -> list[list[int]]:
        """Each question's tokens, from "Question:" to where its answer is read."""
        prompts = []
        for q in questions:
            codes = self.readout.codes
            lines = [
                "Question:",
                q.instructions,
                "",
                "Options:",
                *(f"{c}: {t}" for c, t in zip(codes, q.options, strict=False)),
            ]
            prompts.append(["\n".join([*lines, "", REPLY]), *ANSWER])
        return self.read(prompts)

    def extension(self, q: Question) -> Extension:
        """The extension that answers `q`: a box at a moment of a video is track's (mobius_request.answer)."""
        needs = "track" if q.type == "box" and q.at is not None else q.type
        if needs not in self.extensions:
            raise InvalidRequest(f"{q.id}: MOBIUS answers {needs} questions with its {needs} extension, not loaded")
        return self.extensions[needs]

    def render(self, request: Request) -> Rendering:
        if request.state is None:
            raise InvalidRequest("the state is a string, an object or an array")
        named_once(request)
        if request.images or request.videos:
            asks_about = {f"<image:{i}>" for i in range(1, len(request.images) + 1)}
            asks_about |= {f"<video:{i}>" for i in range(1, len(request.videos) + 1)}
            for question in request.questions:
                said = [as_text(d or "") for _, d in question.criteria]
                texts = [as_text(question.instructions or ""), *(k for k, _ in question.criteria), *said]
                if any(f"<{kind}:{n}>" in asks_about for t in texts for kind, n in ANCHOR.findall(t)):
                    raise InvalidRequest(f"{question.id}: MOBIUS reads media in the state only, not in a question")
        placed = place(request, self.decoded)
        rows, pixels = self.pictures(placed.visuals)
        questions = [a for q in request.questions if q.type in CORE for a in asked(q)]
        for q in questions:
            self.readout.check(q.id, len(q.options))
        prompts: list[Prompt] = []
        listed: list[Asked] = []
        if questions:
            blocks = self.blocks(questions)
            listed = questions if len(questions) <= self.most_listed else []
            state = self.state(placed.state, listed, rows)
            if listed and len(state.ids) + len(state.lead) + max(map(len, blocks)) > POSITIONS:  # too long with it
                listed, state = [], self.state(placed.state, (), rows)
            tails = [state.lead + tuple(b) for b in blocks]
            check(len(state.ids), tails)
            block = len(state.ids)
            prompts += [
                Prompt(state.ids + tail, (Readout(q.id, block + len(tail) - 1),), (block,))
                for q, tail in zip(questions, tails, strict=True)
            ]
        groups: dict[tuple[Any, ...], list[Question]] = {}
        for question in request.questions:
            if question.type not in CORE:
                ext = self.extension(question)
                kind = "text" if question.type in TEXT else ext.kind
                groups.setdefault((kind, *ext.place), []).append(question)
        extended: dict[str, Extended] = {}
        for key, group in sorted(groups.items(), key=lambda g: g[0][1]):  # first those behind the core's read
            if key[0] == "text":
                made, more = self.texts(request, placed, group, listed)
            elif key[0] == "box":
                made, more = self.boxed(placed, group, listed, rows)
            else:
                for together in by_video(group):
                    made, more, moments = self.tracked(request, placed, together)
                    prompts += made
                    extended |= more
                    pixels = {**pixels, **moments}
                continue
            prompts += made
            extended |= more
        return Rendering(request, tuple(prompts), meta=Asks(tuple(questions), extended), pixels=pixels)

    def texts(
        self, request: Request, placed: Placed, group: Sequence[Question], listed: Sequence[Asked]
    ) -> tuple[list[Prompt], dict[str, Extended]]:
        """The prompts of text questions that run together (mobius_request.Request.text_types): behind the core's
        read of the text, or a read of their own with the adapter in it."""
        state = placed.state
        exts = [self.extension(q) for q in group]
        ext = exts[0]
        for q in group:
            check_text(q, request, placed)
        heads = [self.ready(e) for e in exts] if self.ready else []
        del heads  # each adapter in the backbone before its plans are read

        def roles(role: str) -> list[str]:
            return [k for k, r in request.roles if r == role]

        questions = [e.reading(creators(q), roles) for q, e in zip(group, exts, strict=True)]
        asks = [[Asked(q.id, kind, text, options) for kind, text, options in e.asks(question)]
                for q, e, question in zip(group, exts, questions, strict=True)]  # fmt: skip
        flat = [a for part in asks for a in part]
        own = ext.adapt_from is not None
        shown = (flat if ext.lists else ()) if own else (listed if not placed.visuals else ())
        text = self.state(state, shown)
        lead, rows, chars = text.lead, text.rows, text.chars
        between: tuple[int, ...] = ()
        if ext.pre == "types":
            ids, blocks = self.types(flat[0].options, [a.instructions for a in flat])
            between = tuple(ids)
        elif ext.pre == "target":
            part = questions[0]["part"]
            if not isinstance(state, Mapping) or not isinstance(state.get(part), str):
                raise InvalidRequest(f"{group[0].id}: the state is no object with the text to judge under {part!r}")
            ((start, end),) = in_part(state, part, [(0, len(state[part]))])
            again = self.once_more(part, text.body[start:end])
            between = again.ids
            rows = tuple(len(lead) + r for r in again.rows)
            chars = tuple((a + start, b + start) for a, b in again.chars)
            blocks = self.blocks(flat)
        else:
            blocks = self.blocks(flat)
        n = len(text.ids)
        marks: tuple[int, ...]
        if between:
            front, tails = text.ids + lead + between, [tuple(b) for b in blocks]
            marks, adapt_from, at = (n, n + len(lead) + len(between)), n, n
        else:
            front, tails = text.ids, [lead + tuple(b) for b in blocks]
            marks, adapt_from, at = (n,), 0 if own else n, 0
        check(len(front), [max(tails, key=len)])
        words = Words(text.body, list(rows), list(chars), ext.reads) if any(e.points for e in exts) else None
        if words is not None and not own and not between:
            raise UnsupportedModel(f"the {ext.kind} extension points into a read of the state that is not its own")
        name = "\0" + group[0].id  # the readouts of the words its pointer reads
        pointed = tuple(Readout(name, at + r) for r in words.rows) if words is not None else ()
        prompts = [
            Prompt(front + tail, (*(pointed if k == 0 else ()), Readout(a.id, len(front) + len(tail) - 1)), marks,
                   adapter=ext.adapter, adapt_from=adapt_from)
            for k, (a, tail) in enumerate(zip(flat, tails, strict=True))
        ]  # fmt: skip
        extended = {
            q.id: Extended(e, question, tuple(len(a.options) for a in part), words, name, state, placed.text.locate)
            for q, e, question, part in zip(group, exts, questions, asks, strict=True)
        }
        return prompts, extended

    def boxed(
        self, placed: Placed, group: Sequence[Question], listed: Sequence[Asked], rows: Sequence[tuple[int, ...]]
    ) -> tuple[list[Prompt], dict[str, Extended]]:
        """The prompts of box questions (mobius_request.Request.box): behind the core's read of the pictures, read
        at the colons of their four edges."""
        ext = self.extensions["box"]
        if self.ready:
            self.ready(ext)
        if not placed.assets or self.images is None:
            raise InvalidRequest(f"{group[0].id}: a box question needs an image")
        shown = next(iter(placed.assets.values()))
        if len(placed.assets) > 1 or shown.kind == "video" or shown.pictures != 1:
            raise InvalidRequest(
                f"{group[0].id}: MOBIUS boxes the state's only image (one image, or a PDF of one page)"
            )
        own = ext.adapt_from is not None
        state = self.state(placed.state, () if own else listed, rows)
        n, lead = len(state.ids), state.lead
        blocks = self.boxes([q.instructions for q in group])
        tails = [lead + tuple(ids) for ids, _ in blocks]
        check(n, tails)
        prompts = [
            Prompt(state.ids + tail, tuple(Readout(q.id, n + len(lead) + r) for r in edges), (n,),
                   adapter=ext.adapter, adapt_from=0 if own else n)
            for q, tail, (_, edges) in zip(group, tails, blocks, strict=True)
        ]  # fmt: skip
        return prompts, {q.id: Extended(ext, creators(q), EDGES) for q in group}

    def tracked(
        self, request: Request, placed: Placed, group: Sequence[Question]
    ) -> tuple[list[Prompt], dict[str, Extended], dict[int, Any]]:
        """The prompts of track questions, and of boxes at a moment of a video (mobius_request.Request.track): their
        video's frames read anew, in windows, each window's moments a state of its own; and the moments' pixels."""
        ext = self.extensions["track"]
        if self.ready:
            self.ready(ext)
        anchor, video = check_video(group, placed)
        rate = group[0].rate or 1
        at = group[0].at
        where = f"videos[{anchor.split(':')[1][:-1]}]"
        frames, _ = self.decoded.get(
            ("track", video.media.sha256, rate),
            lambda: frames_at(video.media, where, lambda duration: track_times(duration, rate)),
        )
        beside = self.beside(request, placed, anchor)
        prompts: list[Prompt] = []
        pixels: dict[int, Any] = {}
        asked: list[float] = []
        for start, (window, times, wanted) in enumerate(windows(frames, PAIR * rate, at)):
            moments = []
            for k in range(0, len(window), PAIR):
                pair = moment(window[k : k + PAIR])
                # named by its group too: each group's moments are a read of their own, as the creator reads them
                digest = media_digest(medium_part(video.media, f"track/{rate}/{at}/{start}/{k}"))
                pixels[digest] = pair
                count = (pair.shape[1] // SIDE) * (pair.shape[2] // SIDE)
                moments.append((times[k // PAIR], tuple(media_id(digest, row) for row in range(count))))
            state = self.state(beside, (), moments=moments)
            n, lead = len(state.ids), state.lead
            blocks = self.tracks([(q.instructions, wanted) for q in group])
            tails = [lead + tuple(ids) for ids, _ in blocks]
            check(n, tails)
            prompts += [
                Prompt(state.ids + tail, tuple(Readout(q.id, n + len(lead) + r) for r in rows), (n,),
                       adapter=ext.adapter, adapt_from=0 if ext.adapt_from is not None else n)
                for q, tail, (_, rows) in zip(group, tails, blocks, strict=True)
            ]  # fmt: skip
            asked += wanted
        counts = MOMENT * len(asked)
        return prompts, {q.id: Extended(ext, creators(q), counts, times=tuple(asked)) for q in group}, pixels

    def tracks(self, asked: Sequence[tuple[Any, Sequence[float]]]) -> list[tuple[list[int], list[int]]]:
        """Each track question's tokens over the times of a window, and those at which it is read: whether the
        target is visible and its four edges, moment by moment (mobius_prompt.Prompt.tracks)."""
        no, yes, last = self.readout.codes[0], self.readout.codes[1], self.readout.codes[BINS - 1]
        marks = "\n".join(f"{mark}:" for mark in ("visible", *EDGE_NAMES))
        ask = (
            f"For every moment say whether the target is visible ({no}: not visible, {yes}: visible), and give its "
            f"top, bottom, left and right edges, each as a code on a {BINS}-step scale across the frame: {no} is the "
            f"top or left side, {last} the bottom or right side."
        )
        prompts = [
            [
                "\n".join(["Question:", f"Track the target through the video.\nTarget: {as_text(target)}", "", "Track:",
                           ask, "", "Reply with the codes."]),
                *ANSWER,
                "\n".join(f"{time:.1f} seconds\n{marks}" for time in times),
            ]
            for target, times in asked
        ]  # fmt: skip
        return [
            (ids, colons(places, prompt)) for (ids, places), prompt in zip(self.placed(prompts), prompts, strict=True)
        ]

    @staticmethod
    def beside(request: Request, placed: Placed, anchor: str) -> Any:
        """What the state says beside its video (mobius_request.Request.beside): an object of strings without the
        video's anchor, its emptied keys left out; else the state's text without the video's line; None for nothing."""
        state = request.state
        if isinstance(state, Mapping) and all(isinstance(text, str) for text in state.values()):
            said = {key: text.replace(anchor, "").strip() for key, text in state.items()}
            return {key: text for key, text in said.items() if text or state[key] == ""} or None
        return VIDEO_LINE.sub("", placed.text.text).strip() or None

    def input_tokens(self, rendering: Rendering) -> int:
        """Each block read once and every question's block, as the creator's usage counts them."""
        seen: set[tuple[Any, ...]] = set()
        total = 0
        for p in rendering.prompts:
            key: tuple[Any, ...] = (p.adapter if p.adapt_from == 0 else None,)
            last = 0
            for k, mark in enumerate(p.marks):
                key = (*key, p.adapter if k else None, p.tokens[last:mark])
                total += 0 if key in seen else mark - last
                seen.add(key)
                last = mark
            total += len(p.tokens) - last
        return total

    def temperature(self, kind: str, count: int) -> float:
        """The temperature for a question of `kind` with `count` options (mobius_request.Request.temperature)."""
        rule = self.temperatures
        rule = rule.get(kind, rule.get("default", 1.0)) if isinstance(rule, Mapping) else rule
        if isinstance(rule, Mapping):
            rule = rule.get(next(name for name, most in SIZES if count <= most), rule.get("default", 1.0))
        return float(rule or 1.0)

    def scores(self, rendering: Rendering, hidden: Hidden) -> dict[str, mx.array]:
        """Each question's option probabilities ([options, 2] for a set: each option's false, true); an extension's
        question, its rows' probabilities over the codes [rows, 255] and its pointer's over the words, flat."""
        weight = self.readout.weight
        asks: Asks = rendering.meta
        out: dict[str, mx.array] = {}
        for q in rendering.request.questions:
            if q.id in asks.extended:
                e = asks.extended[q.id]
                assert self.ready is not None
                heads = self.ready(e.extension)
                rows = hidden.rows(q.id)
                parts = [Extension.choose(heads, rows, e.counts, e.extension.temperature).reshape(-1)]
                if e.extension.points and e.words is not None:
                    parts.append(Extension.point(heads, hidden.rows(e.group), rows).reshape(-1))
                out[q.id] = mx.concatenate(parts)
                continue
            first: Asked = next(a for a in asks.core if a.id == q.id)
            n = len(first.options)
            logits = hidden.rows(q.id).astype(mx.float32) @ weight[:n].T
            p = mx.softmax(logits / self.temperature(first.kind, n), axis=-1)
            out[q.id] = p if q.type == "set" else p[0]
        return out

    def answer(self, question: Question, scores: Any) -> tuple[tuple[float, ...], dict[str, Any]]:
        p = false_first(question, scores)
        shaped = core_answer(question, p)
        return p, {**shaped, "input_coverage": "complete"} if question.full_input else shaped

    def typed_answer(self, rendering: Rendering, question: Question, scores: mx.array) -> dict[str, Any]:
        """A set: each option's probability of belonging, and those over the threshold. An extension's question: its
        answer as the creator's code makes it, with its spans and its threshold where it has them."""
        asks: Asks = rendering.meta
        if question.id in asks.extended:
            shaped = extended_answer(rendering.request, asks.extended[question.id], cast(list[float], scores.tolist()))
            return {**shaped, "input_coverage": "complete"} if question.full_input else shaped
        yes = dict(zip(question.options, cast(list[float], scores[:, 1].tolist()), strict=True))
        least = THRESHOLD if question.threshold is None else question.threshold
        return {
            "type": "set",
            "selected": [o for o, p in yes.items() if p > least],
            "probabilities": yes,
            "threshold": least,
        }

    def respond(self, rendering: Rendering, response: dict[str, Any]) -> dict[str, Any]:
        """The response as the creator's server gives it: a set's answer as one noul for each option, "<set>.<option>",
        in the place of the question, with the selected options in "sets"; a span's or a verify's spans in "spans";
        and the thresholds used in "thresholds"."""
        sets = {q.id for q in rendering.request.questions if q.type == "set"}
        answers: dict[str, Any] = {}
        found: dict[str, Any] = {}
        spans: dict[str, Any] = {}
        thresholds: dict[str, float] = {}
        for name, answer in response["answers"].items():
            if name in sets:
                answers |= {f"{name}.{o}": {"type": "noul", "noul": p} for o, p in answer["probabilities"].items()}
                found[name] = {"selected": answer["selected"], "probabilities": answer["probabilities"]}
                thresholds[name] = answer["threshold"]
                continue
            answer = dict(answer)
            if "spans" in answer:
                spans[name] = answer.pop("spans")
            if "threshold" in answer:
                thresholds[name] = answer.pop("threshold")
            answers[name] = answer
        more = {"spans": spans, "sets": found, "thresholds": thresholds}
        return {**response, "answers": answers, **{k: v for k, v in more.items() if v}}


def core_answer(question: Question, p: Sequence[float]) -> dict[str, Any]:
    """A core question's answer from its probabilities in its options' order (mobius_request.answer)."""
    count, options = len(p), question.options
    if question.type == "noul":
        return {"type": "noul", "noul": p[0]}
    top = max(range(count), key=lambda i: (p[i], -i))
    if question.type == "choice":
        sure = 1.0 if count == 1 else (p[top] - 1 / count) / (1 - 1 / count)
        return {
            "type": "choice",
            "choice": options[top],
            "confidence": min(1.0, max(0.0, sure)),
            "probabilities": dict(zip(options, p, strict=True)),
        }
    even = sum(abs(i - (count - 1) / 2) for i in range(count)) / count
    away = sum(x * abs(i - top) for i, x in enumerate(p))
    return {
        "type": "score",
        "score": sum(i * x for i, x in enumerate(p)),
        "confidence": 1.0 if count == 1 else min(1.0, max(0.0, 1 - away / even)),
        "legend": dict(question.criteria),
        "probabilities": dict(zip(options, p, strict=True)),
    }


def extended_answer(request: Request, e: Extended, flat: Sequence[float]) -> dict[str, Any]:
    """An extension's answer from its rows' probabilities over the codes and its pointer's over the words (`scores`),
    as the creator's code makes it (mobius_extensions.Extension.answer, mobius_request.Request.box and .asked_for)."""
    chosen = [list(flat[i * CODES : i * CODES + c]) for i, c in enumerate(e.counts)]
    if e.extension.kind == "box":
        return e.extension.box(chosen)
    if e.extension.kind == "track":
        moments = e.extension.moments(chosen, e.times)
        if e.question["type"] == "track":
            return {"type": "track", "track": moments}
        return {"type": "box", **{key: moments[0][key] for key in ("box", "confidence", "time", "visible")}}
    words = e.words
    width = len(words.rows) if words is not None else 0
    rest = flat[len(e.counts) * CODES :]
    pointed = [list(rest[i * width : (i + 1) * width]) for i in range(len(rest) // width)] if width else []
    found, marks, least = e.extension.answer(e.question, chosen, pointed, words, e.state, e.locate)
    out = dict(found)
    if marks is not None:
        out["spans"] = asked_for(request, marks, e.question) if found["type"] == "span" else marks
    if least is not None:
        out["threshold"] = least
    return out


def asked_for(request: Request, marks: list[dict[str, Any]], question: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A span question's marks in the parts of an object state it is about: `over`, else the answer's, else the
    user's (mobius_request.Request.asked_for)."""
    state = request.state
    if not isinstance(state, dict):
        return marks
    over = question.get("over")
    keys = over or [k for k, r in request.roles if r == "answer"] or [k for k, r in request.roles if r == "user"]

    def held(mark: dict[str, Any]) -> bool:
        if "key" in mark:
            return not keys or mark["key"] in keys
        return "asset" in mark and (
            not keys or any(isinstance(state.get(k), str) and mark["asset"] in state[k] for k in keys)
        )

    return [mark for mark in marks if held(mark)]


def by_video(group: Sequence[Question]) -> list[list[Question]]:
    """Track questions, and boxes at a moment, that read their video's frames together: at one rate, and at one
    moment for a box (mobius_request.Request.track)."""
    together: dict[tuple[int, float | None], list[Question]] = {}
    for q in group:
        together.setdefault((q.rate or 1, q.at if q.type == "box" else None), []).append(q)
    return list(together.values())


def check_video(group: Sequence[Question], placed: Placed) -> tuple[str, Any]:
    """The video a track or a box at a moment reads, its anchor and its medium; InvalidRequest when the state shows no
    video, or another image beside it, or the moment is past its end (mobius_media._target)."""
    q = group[0]
    videos = [(anchor, a) for anchor, a in placed.assets.items() if a.kind == "video"]
    if not videos:
        raise InvalidRequest(f"{q.id}: a {q.type} question needs a video")
    if len(placed.assets) > 1:
        raise InvalidRequest(f"{q.id}: MOBIUS reads one video beside no other image here")
    anchor, video = videos[0]
    if q.type == "box" and q.at is not None and not q.at < video.duration:
        raise InvalidRequest(f"{q.id}: at must be within the video's {video.duration:.3f} s")
    return anchor, video


def named_once(request: Request) -> None:
    """InvalidRequest for two answers the response would give one name: a set's options answer as "<set>.<option>"
    beside the other questions (`MobiusFormat.respond`), so a question named "issues.damage" and a set "issues" with
    the option "damage" would leave one answer."""
    names = Counter(
        f"{q.id}.{o}" if q.type == "set" else q.id
        for q in request.questions
        for o in (q.options if q.type == "set" else [""])
    )
    twice = [name for name, n in names.items() if n > 1]
    if twice:
        raise InvalidRequest(f"{twice[0]}: two answers would have this name (a set's options answer as <set>.<option>)")


def check_text(q: Question, request: Request, placed: Placed) -> None:
    """InvalidRequest for a text question its creator's code refuses (mobius_media._check_text_question): no text,
    `over` naming what an object state lacks, a verify without one answer part and a context part, a relation's
    entity whose place does not hold its text."""
    state, roles = request.state, dict(request.roles)
    if not placed.text.has_text():
        raise InvalidRequest(f"{q.id}: a {q.type} question needs text")
    if q.over and (not isinstance(state, Mapping) or any(k not in state for k in q.over)):
        raise InvalidRequest(f"{q.id}: over names keys of an object state")
    if q.type == "verify":
        answers = [k for k, r in roles.items() if r == "answer"]
        if len(answers) != 1 or "context" not in roles.values():
            raise InvalidRequest(f"{q.id}: verify reads one answer part (roles) against context parts")
    for end in (q.head, q.tail) if q.type == "relation" else ():
        if not isinstance(end, Mapping) or end.get("start") is None:
            continue
        key = end.get("key")
        if isinstance(state, Mapping) and isinstance(key, str) and isinstance(state.get(key), str):
            source = state[key]
        elif isinstance(state, str) and key is None:
            source = state
        else:
            raise InvalidRequest(f"{q.id}: an entity's start and end need a string state or the key holding them")
        if source[end["start"] : end["end"]] != end["text"]:
            raise InvalidRequest(f"{q.id}: an entity's start and end do not cover its text")


def check(before: int, tails: Sequence[Sequence[int]]) -> None:
    """ContextTooLong for a request longer than the model reads; nothing is cut (mobius_request.Request.check)."""
    longest, held = before + max(map(len, tails)), before + sum(map(len, tails))
    if longest > POSITIONS or held > TOKENS:
        raise ContextTooLong(
            f"the request takes {held:,} tokens, {longest:,} with its longest question alone; the model reads at "
            f"most {TOKENS:,}, and {POSITIONS:,} with one question"
        )


def colons(places: Sequence[tuple[int, int]], prompt: Sequence[str]) -> list[int]:
    """The tokens that hold the colons of a prompt's last part, where an edge is asked for (mobius_prompt.colons)."""
    start, rows, row = sum(map(len, prompt[:-1])), [], 0
    for mark in re.finditer(r":(?=\n|$)", prompt[-1]):
        while places[row][1] < start + mark.end():
            row += 1
        rows.append(row)
    return rows


class Mobius(AdapterBase):
    api = API_VERSION
    name = "vllm-sr/mobius"
    files = (
        "config.json",
        "decision_config.json",
        "tokenizer.json",
        "readout.safetensors",
        "model*.safetensors",
        "model.safetensors.index.json",
        "processor_config.json",
        VISION,
        "FINGERPRINT.json",
        *(f"extensions/{name}/{file}" for name in EXTENSIONS for file in PARTS),
    )

    def matches(self, model: ModelDir) -> bool:
        config = model.json("decision_config.json")
        return isinstance(config, dict) and config.get("format_id") == FORMAT_ID

    def load(self, model: ModelDir, ctx: LoadContext) -> Loaded:
        config = model.json("decision_config.json")
        loop = config.get("recurrence") or {}
        if config.get("layout") != LAYOUT or config.get("mode") != "prefix_bidir" or loop.get("scope", "all") != "all":
            raise UnsupportedModel(f"{model.path}: decision_config.json asks for a form of MOBIUS ippon does not read")
        if (config.get("question_list") or {}).get("beyond", "none") != "none":
            raise UnsupportedModel(f"{model.path}: a list of questions in groups is not supported")
        weights = ctx.weights(model, exclude=("readout.safetensors",))
        depth = recurrence(loop) if loop else None
        backbone = ctx.backbone(qwen35, model, weights=weights, causal=False, block=True, recurrence=depth)
        readout = CodeReadout.load(ctx, model, config["codes"], 1.0, key="readout")
        fmt = MobiusFormat.of(model.file("tokenizer.json"), config, readout)
        fmt.images = vision(model, ctx, backbone, fmt.control[IMAGE])
        fmt.extensions = extensions(model, len(backbone.layers), fmt.enlarge)
        fmt.ready = ready(model, ctx, backbone)
        return Loaded(
            backbone,
            fmt,
            {
                "temperature": config.get("temperature"),
                "recurrence": loop or None,
                "listed": fmt.most_listed,
                "media": sorted(fmt.media) or None,
                "extensions": sorted(fmt.extensions) or None,
            },
        )


def extensions(model: ModelDir, layers: int, enlarge: int) -> dict[str, Extension]:
    """The checkpoint's extensions (extensions/<name>/extension.json), by the type each answers; UnsupportedModel
    for one made for another version of the core (FINGERPRINT.json's "core"), or read in a way ippon does not."""
    core = model.json("FINGERPRINT.json").get("core") if model.has("FINGERPRINT.json") else None
    found: dict[str, Extension] = {}
    for name in EXTENSIONS:
        folder = f"extensions/{name}"
        if not all(model.has(f"{folder}/{file}") for file in PARTS):
            continue
        rules = model.json(f"{folder}/extension.json")
        if core and rules.get("core_fingerprint") != core:
            raise UnsupportedModel(f"{model.path}: the {name} extension belongs to another version of the model")
        ext = Extension.of(folder, rules, layers)
        if ext.kind == "box" and ext.enlarge != enlarge:
            raise UnsupportedModel(f"{model.path}: the box extension enlarges pictures otherwise than the core")
        found[ext.kind] = ext
    return found


def ready(model: ModelDir, ctx: LoadContext, backbone: Backbone) -> Callable[[Extension], Heads]:
    """An extension's heads, read on its first question, its adapter (alpha / rank times its factors, on the layers'
    projections) put in the backbone then, once for those that share it, so a load that asks none holds neither."""
    held: dict[str, Heads] = {}

    def heads(ext: Extension) -> Heads:
        if ext.kind not in held:
            if ext.adapter not in backbone.adapters():
                w = ctx.weights(model, [f"{ext.folder}/adapter.safetensors"])
                factors = {k.removeprefix("text."): w.get(k, mx.float32) for k in list(w.tensors)}
                size = ext.rules["adapter_spec"]
                backbone.add_adapter(
                    ext.adapter, qwen35.low_rank(factors, size["alpha"] / size["rank"], len(backbone.layers))
                )
            w = ctx.weights(model, [f"{ext.folder}/heads.safetensors"])
            got = {k: w.get(k, mx.float32) for k in list(w.tensors)}
            held[ext.kind] = Heads(
                got["readout.weight"],
                got.get("pointer.U"),
                got.get("pointer.V"),
                got.get("pointer.s"),
                got.get("pointer.b"),
            )
        return held[ext.kind]

    return heads


def vision(model: ModelDir, ctx: LoadContext, backbone: Backbone, token: int) -> QwenImages | None:
    """The checkpoint's vision tower (vision/model.safetensors, read on the first picture), or None for a folder
    without it; UnsupportedModel when config.json's image token is not the tokenizer's."""
    if not model.has(VISION) or not model.has("processor_config.json"):
        return None
    if model.config.get("image_token_id") != token:
        raise UnsupportedModel(f"{model.path}: config.json's image_token_id is not the tokenizer's <|image_pad|>")
    image = ImageConfig.from_hf(model.json("processor_config.json"))
    VisionConfig.from_hf(model.config).check(image)
    loader = encoder_loader(QwenVision.load, model, ctx, backbone, weights=lambda: ctx.weights(model, [VISION]))
    return QwenImages(image, False, token, loader, budget=None)


def recurrence(loop: Mapping[str, Any]) -> Recurrence:
    """decision_config.json's "recurrence" (mobius_network.way_through): blocks of layers [first, last) each read once
    a lap, every lap a step of 1/laps toward the block's output."""
    steps = [float(s) for s in loop["steps"]]
    if not steps or any(s != 1 / len(steps) for s in steps):
        raise UnsupportedModel(f"recurrent depth with steps {steps}: only equal steps of 1/laps are supported")
    return Recurrence(tuple((int(a), int(b) - 1) for a, b in loop["blocks"]), len(steps))
