"""vllm-sr MOBIUS's six extensions: Extract, Span, Verify, Relation, Box and Track. A port of mobius_extensions.py
(Apache-2.0, shipped in the model repository), with the parts of mobius_request.py that answer them.

An extension is a small part on the frozen core, in the checkpoint's extensions/<name>/: an adapter (rank 16 on every
projection of every layer, in fp32), a readout of its own [255, hidden], and a pointer for the types that point into a
text. Its extension.json says how it reads:

- design "fork" 0: its questions go on from the core's read of the state, with the adapter on their own tokens only.
  Above 0 it reads the state once more, with its adapter in the last `fork` layers (Extract and Span: all of them), a
  read no other question goes on from. Extensions that share an adapter hold it once.
- design "pre": what stands between the state and its questions, read once with the adapter: Relation's list of its
  types with their codes, Verify's part to judge once more.

Each question becomes one or more questions of the core's kind (`asks`): Extract asks whether the value is stated,
Span whether the text holds each label, Verify whether the part is supported and which of it is not, Relation which
of its types holds from the head to the tail. Box reads four edges, each a distribution over 128 codes, and Track
whether the target is visible and its edges, moment by moment. The pointer gives every word of the text (one token
of each, `mobius_typed.Words`) a probability of belonging to the answer, and `answer` makes one answer of it all.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from ..errors import UnsupportedModel
from ..schema import as_text
from .mobius_typed import Strings, Words, box_of, in_part, runs, sentences, spans, trimmed, value
from .mobius_values import normalize

EXTENSIONS = ("box", "extract", "relation", "span", "track", "verify")  # their folders under extensions/
TEXT = ("extract", "span", "verify", "relation")  # the types that read the state's text
POINTS = ("extract", "span", "verify")  # those that point into it
SUPPORTED = 'Is the target fully supported by the evidence? Target: the state\'s "{part}" part; evidence: {evidence}.'
UNSUPPORTED = 'Which parts of the state\'s "{part}" part does the evidence not support?'
RELATION = "Which relation holds from the head entity to the tail entity?\nHead: {head}\nTail: {tail}"
CODES = 255  # a readout's rows
BINS = 128  # the codes a box's edge is read over
EDGES = (BINS,) * 4
MOMENT = (2, *EDGES)  # a track's moment: visible or not, then the four edges
NOUL = ("No / false", "Yes / true")


@dataclass(frozen=True)
class Heads:
    """An extension's heads (heads.safetensors), in fp32: its readout and its pointer."""

    readout: mx.array  # [255, hidden]
    of_words: mx.array | None  # pointer.U [hidden, rank]
    of_questions: mx.array | None  # pointer.V [hidden, rank]
    sharpness: mx.array | None  # pointer.s [1]
    level: mx.array | None  # pointer.b [1]


@dataclass(frozen=True)
class Extension:
    """One extension's rules (extension.json), as its code reads them."""

    kind: str
    folder: str  # extensions/<name>, in the checkpoint
    rules: Mapping[str, Any]
    adapter: str  # the backbone's name for its adapter: the first 16 digits of its sha256
    adapt_from: int | None  # the layer from which its own read of the state runs the adapter; None: no read of its own
    pre: str  # "types", "target" or ""
    reads: str  # which token of a word the pointer reads (`Words`)
    lists: bool  # whether its own read lists its questions in front of the state
    enlarge: int  # the area a picture is enlarged toward for it
    temperature: float
    how: Mapping[str, Any]  # its decode: thresholds and the rules of a span's edges
    calibration: Sequence[Sequence[float]] | None  # a box's confidence, [raw, calibrated] points

    @classmethod
    def of(cls, folder: str, rules: Mapping[str, Any], layers: int) -> Extension:
        design = rules["design"]
        fork = design.get("fork")
        if fork and fork != layers:  # its adapter on the state in some layers only: not one of the six
            raise UnsupportedModel(
                f"the {rules['type']} extension reads the state with its adapter in {fork} of the "
                f"{layers} layers; ippon runs an adapter in all of them"
            )
        return cls(
            rules["type"],
            folder,
            rules,
            rules["adapter_sha256"][:16],
            layers - fork if fork else None,
            design.get("pre") or "",
            design.get("unit_read", "last"),
            design.get("header") == "branches",
            design.get("min_pixels") or 0,
            float(rules.get("temperature") or 1.0),
            rules.get("decode") or {},
            rules.get("box_calibration"),
        )

    @property
    def points(self) -> bool:
        return self.kind in POINTS

    @property
    def place(self) -> tuple[bool, str, str]:
        """What questions that run together share: whether the state is read again, the adapter, the design."""
        return self.adapt_from is not None, self.adapter, json.dumps(self.rules["design"])

    # -- the heads ------------------------------------------------------------------------------------------------

    @staticmethod
    def choose(heads: Heads, last: mx.array, counts: Sequence[int], temperature: float) -> mx.array:
        """[rows, 255]: each row's probabilities over its first `counts` codes, the rest 0."""
        scores = (last.astype(mx.float32) @ heads.readout.T) / temperature
        beyond = mx.arange(scores.shape[1])[None] >= mx.array(list(counts))[:, None]
        return mx.softmax(mx.where(beyond, -mx.inf, scores), axis=-1)

    @staticmethod
    def point(heads: Heads, text: mx.array, last: mx.array) -> mx.array:
        """[questions, words]: for every question (`last`) each word's probability of belonging to the answer."""
        assert heads.of_words is not None
        assert heads.of_questions is not None
        assert heads.sharpness is not None
        assert heads.level is not None
        words = unit(text.astype(mx.float32)) @ heads.of_words
        asked = unit(last.astype(mx.float32)) @ heads.of_questions
        return mx.sigmoid(heads.sharpness * (asked @ words.T) / math.sqrt(words.shape[1]) + heads.level)

    # -- what it is asked -------------------------------------------------------------------------------------------

    def reading(self, question: Mapping[str, Any], roles: Callable[[str], list[str]]) -> dict[str, Any]:
        """A question with what the state's roles say about it: Verify's part and its evidence."""
        if self.kind != "verify":
            return dict(question)
        return {**question, "part": (roles("answer") or ["answer"])[0], "evidence": roles("context") or ["context"]}

    def asks(self, question: Mapping[str, Any]) -> list[tuple[str, str, tuple[str, ...]]]:
        """The questions of the core's kind that make up one of this kind: each one's kind, instructions and
        options' texts."""
        if self.kind == "extract":
            what = as_text(question.get("instructions") or "What is the value?")
            kind = question.get("value", "text")
            return [("noul", f"{what}\n\nValue type: {kind}. Is the value stated in the state?", NOUL)]
        if self.kind == "span":
            what = as_text(question.get("instructions") or "Which spans of the state match the label?")
            return [
                label(what, name if meaning in (None, "") else f"{name}: {as_text(meaning)}")
                for name, meaning in question["criteria"].items()
            ]
        if self.kind == "verify":
            evidence = ", ".join(f'"{key}"' for key in question["evidence"])
            return [
                ("noul", SUPPORTED.format(part=question["part"], evidence=evidence), NOUL),
                label(UNSUPPORTED.format(part=question["part"]), "unsupported"),
            ]
        head, tail = (
            end["text"] if isinstance(end, Mapping) else str(end) for end in (question["head"], question["tail"])
        )
        kinds = tuple(t["name"] if t.get("description") is None else f"{t['name']}: {as_text(t['description'])}"
                      for t in self.rules["relations"])  # fmt: skip
        return [("choice", RELATION.format(head=head, tail=tail), kinds)]

    # -- what it answers --------------------------------------------------------------------------------------------

    def answer(
        self,
        question: Mapping[str, Any],
        chosen: list[list[float]],
        pointed: list[list[float]],
        w: Words | None,
        state: Any,
        locate: Callable[[int, int], dict[str, Any] | None] | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None, float | None]:
        """One answer from the probabilities of its asks (`chosen`) and over the words `w` (`pointed`), its spans and
        the threshold used. `locate` leads from a place in the state's text to the string or the page it is from."""
        if self.kind == "relation":
            return self._relation(chosen[0])
        assert w is not None

        def found(place: Sequence[int]) -> dict[str, Any]:
            start, end = place
            return (locate(start, end) if locate else None) or {"text": w.text[start:end], "start": start, "end": end}

        likely = [w.spread(p) for p in pointed]
        strings = Strings(w.text) if isinstance(state, (Mapping, list)) else None
        if self.kind == "extract":
            return self._extract(question, chosen[0][1], likely[0], w, strings, found)
        if self.kind == "span":
            return self._span(question, [p[1] for p in chosen], likely, w, strings, found)
        return self._verify(question, chosen[0][1], chosen[1][1], likely[1], w, strings, state, found)

    def _relation(self, p: list[float]) -> tuple[dict[str, Any], None, None]:
        names = ["none" if t["name"] == "no_relation" else t["name"] for t in self.rules["relations"]]
        top = max(range(len(p)), key=p.__getitem__)
        sure = 1.0 if len(p) == 1 else max(0.0, (p[top] - 1 / len(p)) / (1 - 1 / len(p)))
        answer = {
            "type": "relation",
            "relation": names[top],
            "confidence": sure,
            "probabilities": dict(zip(names, p, strict=True)),
        }
        return answer, None, None

    def _extract(
        self,
        question: Mapping[str, Any],
        stated: float,
        likely: list[float],
        w: Words,
        strings: Strings | None,
        found: Callable[[Sequence[int]], dict[str, Any]],
    ) -> tuple[dict[str, Any], None, None]:
        out: dict[str, Any] = {
            "type": "extract",
            "found": stated,
            "value": None,
            "text": None,
            "start": None,
            "end": None,
        }
        kind, language = question.get("value", "text"), question.get("locale")
        found_at = value(w, likely, kind, language, self.how)
        place = strings.kept(found_at) if found_at and strings else found_at
        if place:
            meant = normalize(kind, strings.said(place) if strings else w.text[slice(*place)], language)
            out.update(value=meant and meant["value"], **found(place))
        return out, None, None

    def _span(
        self,
        question: Mapping[str, Any],
        holds: list[float],
        likely: list[list[float]],
        w: Words,
        strings: Strings | None,
        found: Callable[[Sequence[int]], dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
        gate = self.how.get("gate")
        least = float(question.get("threshold", 0.5 if gate is None else gate))
        names = list(question["criteria"])
        there = {name: p for name, p, held in zip(names, likely, holds, strict=True) if held >= least}
        places = spans(w, there, self.how) if there else {}
        marks = []
        for order, (name, held) in enumerate(zip(names, holds, strict=True)):
            mine = places.get(name, [])
            marks += [
                (place[0], place[1], order, name, held) for place in (strings.all_kept(mine) if strings else mine)
            ]
        shaped = [
            {"label": name, **found((int(start), int(end))), "probability": held}
            for start, end, _, name, held in sorted(marks, key=lambda m: m[:3])
        ]
        return {"type": "span", "noul": max(holds)}, shaped, least

    def _verify(
        self,
        question: Mapping[str, Any],
        supported: float,
        unsupported: float,
        likely: list[float],
        w: Words,
        strings: Strings | None,
        state: Any,
        found: Callable[[Sequence[int]], dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
        least = float(question.get("threshold", 0.5))
        agree = self.rules.get("returns") == "consistent"
        part = question["part"]
        places: list[Any] = []
        if likely and (agree or unsupported >= 0.5):
            high, low = self.how.get("high", 0.5), self.how.get("low", 0.5)
            places = [trimmed(w.text, w.chars[first][0], w.chars[end - 1][1]) for first, end in runs(likely, high, low)]
            if strings:
                ((start, end),) = in_part(state, part, [(0, len(state[part]))])
                places = [trimmed(w.text, max(a, start), min(b, end)) for a, b in places]
                places = strings.all_kept([place for place in places if place[0] < place[1]])
            places = [list(place) for place in places if place[0] < place[1]]
        if agree and supported >= least:
            places = []
        elif agree and not places and likely:  # not supported, but no word stands out: the sentence of the likeliest
            start, end = w.chars[max(range(len(likely)), key=likely.__getitem__)]
            said = state[part] if isinstance(state, Mapping) else state
            held = (p for p in in_part(state, part, sentences(said)) if start < p[1] and p[0] < end)
            places = [next(held, (start, end))]
        return {"type": "verify", "noul": supported}, [{"label": "unsupported", **found(p)} for p in places], least

    def box(self, chosen: list[list[float]]) -> dict[str, Any]:
        """A box from its four edges' probabilities."""
        box, sure = box_of(chosen, self.calibration)
        return {"type": "box", "box": box, "confidence": sure}

    def moments(self, chosen: list[list[float]], times: Sequence[float]) -> list[dict[str, Any]]:
        """A track's moments: at each time the box, its confidence and whether the target is visible."""
        out = []
        for k, time in enumerate(times):
            visible, *edges = chosen[len(MOMENT) * k : len(MOMENT) * (k + 1)]
            box, sure = box_of(edges, self.calibration)
            out.append({"time": time, "box": box, "confidence": sure, "visible": visible[1]})
        return out


def label(what: str, name: str) -> tuple[str, str, tuple[str, ...]]:
    return "noul", f"{what}\n\nLabel: {name}", NOUL


def unit(x: mx.array) -> mx.array:
    """`x` over its length, as torch.nn.functional.normalize does."""
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
