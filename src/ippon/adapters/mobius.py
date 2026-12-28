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

The input tokens count the state once and every question's block, as the creator's usage does. A question that asks
for the full input gets "input_coverage": "complete", since nothing is ever cut: a request longer than the model reads
is refused. The creator's code refuses a request with no state and a score of more than 10 levels, and so does ippon.
One extension: a choice given as a list of labels is accepted (the creator's code takes only a map) and shown as the
map of those labels without descriptions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from ..adapter import AdapterBase, FormatBase, Hidden, LoadContext, Loaded, Rendering
from ..arch import qwen35
from ..arch.common import Recurrence
from ..errors import ContextTooLong, InvalidRequest, UnsupportedModel
from ..model_dir import API_VERSION, ModelDir
from ..plan import Prompt, Readout
from ..readout import CodeReadout
from ..schema import Question, QuestionType, Request, as_text, false_first
from ..tokenizer import Tokenizer
from .d3 import NOUL_DESCRIPTIONS, SYSTEM_PROMPT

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


class Control(str):
    """A control token of the chat template: added by its id, never found in a text."""


START, END, THINK, THOUGHT = Control("<|im_start|>"), Control("<|im_end|>"), Control("<think>"), Control("</think>")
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

    @classmethod
    def of(cls, tokenizer: Path, config: Mapping[str, Any], readout: CodeReadout) -> MobiusFormat:
        """The format of a checkpoint's tokenizer.json, read as it stands (as the creator's code reads it), and its
        decision_config.json."""
        whole = Tokenizer.from_file(tokenizer)
        control = {t.content: i for i, t in whole.backend.get_added_tokens_decoder().items()}
        missing = {START, END, THINK, THOUGHT} - set(control)
        if missing:
            raise UnsupportedModel(f"{tokenizer}: no {sorted(missing)[0]} token")
        most = int((config.get("question_list") or {}).get("most", 128))
        return cls(whole.without_added(), control, readout, config.get("temperature"), most)

    @property
    def typed(self) -> frozenset[str]:
        return frozenset({"set"})

    def most_options(self, kind: QuestionType) -> int | None:
        return MAX_LEVELS if kind == "score" else len(self.readout.codes)

    def read(self, prompts: Sequence[Sequence[str]]) -> list[list[int]]:
        """Each prompt's tokens: its control tokens by id, each run of text between them read on its own."""
        runs: list[str] = []
        plans: list[list[str | None]] = []
        for parts in prompts:
            plan: list[str | None] = []
            text = ""
            for part in [*parts, None]:
                if part is not None and not isinstance(part, Control):
                    text += part
                    continue
                if text:
                    plan.append(None)
                    runs.append(text)
                    text = ""
                if part is not None:
                    plan.append(part)
            plans.append(plan)
        encoded = iter(self.tokenizer.encode_batch(runs))
        return [[t for part in plan for t in ([self.control[part]] if part else next(encoded))] for plan in plans]

    def state(self, state: Any, listed: Sequence[Asked]) -> State:
        """The state's tokens and those that open every question (mobius_prompt.Prompt.state): the state ends with the
        last token wholly within its text."""
        body = "(empty)" if state == "" else as_text(state)
        user = f"user\n{listing(listed)}State:\n{body}\n\n"
        head = self.read([[START, f"system\n{SYSTEM_PROMPT}", END, "\n", START]])[0]
        ((ids, offsets),) = self.tokenizer.encode_offsets([user])
        end = len(user) - 2
        cut = next((i for i, (_, stop) in enumerate(offsets) if stop > end), len(ids))
        return State(tuple(head + ids[:cut]), tuple(ids[cut:]))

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

    def render(self, request: Request) -> Rendering:
        if request.state is None:
            raise InvalidRequest("the state is a string, an object or an array")
        questions = [a for q in request.questions for a in asked(q)]
        for q in questions:
            self.readout.check(q.id, len(q.options))
        blocks = self.blocks(questions)
        listed = questions if len(questions) <= self.most_listed else []
        state = self.state(request.state, listed)
        if listed and len(state.ids) + len(state.lead) + max(map(len, blocks)) > POSITIONS:  # too long with its list
            state = self.state(request.state, ())
        tails = [state.lead + tuple(b) for b in blocks]
        longest, held = len(state.ids) + max(map(len, tails)), len(state.ids) + sum(map(len, tails))
        if longest > POSITIONS or held > TOKENS:
            raise ContextTooLong(
                f"the request takes {held:,} tokens, {longest:,} with its longest question alone; the model reads at "
                f"most {TOKENS:,}, and {POSITIONS:,} with one question"
            )
        block = len(state.ids)
        prompts = tuple(
            Prompt(state.ids + tail, (Readout(q.id, block + len(tail) - 1),), (block,))
            for q, tail in zip(questions, tails, strict=True)
        )
        return Rendering(request, prompts, meta=questions)

    def input_tokens(self, rendering: Rendering) -> int:
        """The state once and every question's block, as the creator's usage counts them."""
        block = rendering.prompts[0].marks[0]
        return block + sum(len(p.tokens) - block for p in rendering.prompts)

    def temperature(self, kind: str, count: int) -> float:
        """The temperature for a question of `kind` with `count` options (mobius_request.Request.temperature)."""
        rule = self.temperatures
        rule = rule.get(kind, rule.get("default", 1.0)) if isinstance(rule, Mapping) else rule
        if isinstance(rule, Mapping):
            rule = rule.get(next(name for name, most in SIZES if count <= most), rule.get("default", 1.0))
        return float(rule or 1.0)

    def scores(self, rendering: Rendering, hidden: Hidden) -> dict[str, mx.array]:
        """Each question's option probabilities ([options, 2] for a set: each option's false, true)."""
        weight = self.readout.weight
        out: dict[str, mx.array] = {}
        for q in rendering.request.questions:
            first: Asked = next(a for a in rendering.meta if a.id == q.id)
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
        """A set: each option's probability of belonging, and those over the threshold."""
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
        in the place of the question, with the selected options in "sets" and its threshold in "thresholds"."""
        sets = {q.id for q in rendering.request.questions if q.type == "set"}
        if not sets:
            return response
        answers: dict[str, Any] = {}
        found: dict[str, Any] = {}
        thresholds: dict[str, float] = {}
        for name, answer in response["answers"].items():
            if name not in sets:
                answers[name] = answer
                continue
            answers |= {f"{name}.{o}": {"type": "noul", "noul": p} for o, p in answer["probabilities"].items()}
            found[name] = {"selected": answer["selected"], "probabilities": answer["probabilities"]}
            thresholds[name] = answer["threshold"]
        return {**response, "answers": answers, "sets": found, "thresholds": thresholds}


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
        return Loaded(
            backbone,
            fmt,
            {"temperature": config.get("temperature"), "recurrence": loop or None, "listed": fmt.most_listed},
        )


def recurrence(loop: Mapping[str, Any]) -> Recurrence:
    """decision_config.json's "recurrence" (mobius_network.way_through): blocks of layers [first, last) each read once
    a lap, every lap a step of 1/laps toward the block's output."""
    steps = [float(s) for s in loop["steps"]]
    if not steps or any(s != 1 / len(steps) for s in steps):
        raise UnsupportedModel(f"recurrent depth with steps {steps}: only equal steps of 1/laps are supported")
    return Recurrence(tuple((int(a), int(b) - 1) for a, b in loop["blocks"]), len(steps))
