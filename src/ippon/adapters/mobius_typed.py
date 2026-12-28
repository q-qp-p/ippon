"""vllm-sr MOBIUS's pointers and boxes: from probabilities to places in a text, values and boxes. A port of
mobius_spans.py and mobius_boxes.py (Apache-2.0, shipped in the model repository).

The extensions Extract, Span and Verify point: they give every word of the text a probability of belonging to the
answer, which become places here: the words of a text (`Words`), the runs of likely words (`spans`), the one best value
(`value`), and, where the text was JSON, the place inside the caller's own string (`Strings`). Box and Track read four
edges, each a distribution over a scale of 128 steps across the picture: a box stands at their means (`box_of`), and its
confidence is the share of boxes drawn from them that overlap it by half or more, moved by the extension's
calibration where it has one.
"""

# ruff: noqa: RUF001  (the brackets and marks of many scripts are the point)

from __future__ import annotations

import bisect
import contextlib
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .mobius_values import dates, normalize

Place = tuple[int, int]

_WIDE = "⺀-⿿　-〿぀-ヿ㄀-ㇿ㐀-䶿一-鿿ꀀ-꓏가-힯豈-﫿︰-﹏＀-￯"  # scripts that write no blanks: one character, one word
_WORD = re.compile(
    rf"(?:https?://|www\.)[^\s\]\)\}}>「」『』\"'“”{_WIDE}]+" rf"|(?:(?![{_WIDE}])[^\W_]|[@._\-+])+" r"|\S"
)
_LETTER = re.compile(r"[^\W_]")
_EDGE = set("[](){}<>「」『』【】《》〈〉\"'“”‘’«»‹›")
_MARKS = ".-_+@"


def words(text: str) -> list[Place]:
    """Where the words of ``text`` stand. A web address is one word, a mark by itself too."""
    return [match.span() for match in _WORD.finditer(text)]


class Words:
    """The tokens of a text grouped into words. A pointer reads one token of each word (`rows`) and `spread` gives
    its probability to the others.

    `read` says which: the "first", or the "last" one with a letter, which has seen the whole word; with "edge" the
    marks that end a word ("Paris.") are read as words of their own.
    """

    def __init__(self, text: str, rows: Sequence[int], chars: Sequence[Place], read: str):
        self.text, self.chars = text, list(chars)
        self.of, tokens = self._grouped(read)
        self.rows = [rows[token] for token in tokens]

    def _grouped(self, read: str) -> tuple[list[int], list[int]]:
        """Each token's word (-1: none), and the token that is read for each word."""
        starts_ends = words(self.text)
        starts = [start for start, _ in starts_ends]
        of: list[int] = []
        seen: dict[int, int] = {}
        for start, end in self.chars:
            at = next((c for c in range(start, end) if not self.text[c].isspace()), None)
            word = bisect.bisect_right(starts, at) - 1 if at is not None else -1
            inside = at is not None and word >= 0 and at < starts_ends[word][1]
            of.append(seen.setdefault(word, len(seen)) if inside else -1)
        first: dict[int, int] = {}
        for token, word in enumerate(of):
            if word >= 0:
                first.setdefault(word, token)
        if read == "first":
            return of, list(first.values())
        letters = [any(c.isalnum() for c in self.text[a:b]) for a, b in self.chars]
        if read == "last":
            last = dict(first)
            for token, word in enumerate(of):
                if word >= 0 and (letters[token] or not letters[last[word]]):
                    last[word] = token
            return of, list(last.values())
        ends = {word: token for token, word in enumerate(of) if word >= 0 and letters[token]}
        split, tokens, number = [-1] * len(of), list[int](), dict[int, int]()
        for token, word in enumerate(of):
            if word < 0:
                continue
            behind = word in ends and token > ends[word]
            if behind or word not in number:
                number.setdefault(word, len(tokens))
                split[token] = len(tokens)
                tokens.append(token if behind else ends.get(word, token))
            else:
                split[token] = number[word]
        return split, tokens

    def spread(self, each: Sequence[float]) -> list[float]:
        """A probability for every token: its word's, or between two words the lower of the two."""
        own = [each[word] if word >= 0 else None for word in self.of]
        before, after, held = [], [], 0.0
        for p in own:
            held = held if p is None else p
            before.append(held)
        held = 0.0
        for p in reversed(own):
            after.append(held)
            held = held if p is None else p
        return [min(b, a) if p is None else p for p, b, a in zip(own, before, reversed(after), strict=True)]


# -- many spans --------------------------------------------------------------------------------------------------------


def runs(p: Sequence[float], high: float, low: float) -> list[Place]:
    """Neighbouring tokens with at least ``low``, as [first, end), wherever one of them has ``high``."""
    out, first, sure = [], None, False
    for token, x in enumerate([*p, -1.0]):
        if x >= low:
            first = token if first is None else first
            sure = sure or x >= high
        elif first is not None:
            if sure:
                out.append((first, token))
            first, sure = None, False
    return out


def trimmed(text: str, start: int, end: int, extra: Any = ()) -> Place:
    """A span without the blanks (and ``extra`` characters) at its ends."""
    while start < end and (text[start].isspace() or text[start] in extra):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in extra):
        end -= 1
    return start, end


def spans(w: Words, likely: Mapping[str, Sequence[float]], how: Mapping[str, Any]) -> dict[str, list[list[int]]]:
    """Each label's spans in the text. `likely`: for every label a probability for every token. `how` (all
    optional): "high" and "low" (`runs`); "cross_label": a token goes to the likeliest label only; "units": whole
    words; "bridge": two spans of a label around one weak word are one; "edges": "labelled" keeps brackets and quotes
    that are likely themselves; "min_chars": shorter spans go.
    """
    high = float(how.get("high", 0.5))
    low = float(how.get("low", high))
    plain = not (how.get("cross_label") or how.get("units") or how.get("bridge"))
    if not plain and not how.get("cross_label") and len(likely) > 1:
        return {label: spans(w, {label: p}, how)[label] for label, p in likely.items()}
    shortest = how.get("min_chars") or {}
    out: dict[str, list[list[int]]] = {label: [] for label in likely}

    def add(label: str, start: int, end: int) -> None:
        if end > start and end - start >= int(shortest.get(label, shortest.get("*", 0))):
            out[label].append([start, end])

    if plain:
        for label, p in likely.items():
            for first, end in runs(p, high, low):
                add(label, *trimmed(w.text, w.chars[first][0], w.chars[end - 1][1]))
        return out

    owner: list[str | None] = [None] * len(w.chars)
    score = [0.0] * len(w.chars)
    for label, p in likely.items():
        for first, end in runs(p, high, low):
            for token in range(first, end):
                if owner[token] is None or p[token] > score[token]:
                    owner[token], score[token] = label, p[token]
    own = list(owner)
    valid = [end > start for start, end in w.chars]
    of, starts_ends = [], words(w.text)
    starts = [start for start, _ in starts_ends]
    for start, end in w.chars:
        at = next((c for c in range(start, end) if not w.text[c].isspace()), None)
        word = bisect.bisect_right(starts, at) - 1 if at is not None else -1
        of.append(word if at is not None and word >= 0 and at < starts_ends[word][1] else -1)
    if how.get("units"):
        _whole_words(w, owner, score, likely, of, valid)
    found = _labelled_runs(owner, valid)
    if how.get("bridge"):
        found = _bridged(found, likely, of, valid, low * float(how.get("bridge_frac", 0.5)))
    for label, first, last in found:
        start, end = w.chars[first][0], w.chars[last][1]
        if not how.get("units"):
            add(label, *trimmed(w.text, start, end))
        elif how.get("edges") != "labelled":
            add(label, *trimmed(w.text, start, end, _EDGE))
        else:
            held = {c for t in range(first, last + 1) if own[t] == label for c in range(*w.chars[t])}
            while start < end and (w.text[start].isspace() or (w.text[start] in _EDGE and start not in held)):
                start += 1
            while end > start and (w.text[end - 1].isspace() or (w.text[end - 1] in _EDGE and end - 1 not in held)):
                end -= 1
            add(label, start, end)
    return {label: sorted(places) for label, places in out.items()}


def _whole_words(
    w: Words,
    owner: list[str | None],
    score: list[float],
    likely: Mapping[str, Sequence[float]],
    of: Sequence[int],
    valid: Sequence[bool],
) -> None:
    """Every word belongs to one label, wholly: the label with most votes, over all of its letters."""
    token, count = 0, len(owner)
    while token < count:
        if of[token] < 0:
            token += 1
            continue
        last = token
        while last + 1 < count and (of[last + 1] == of[token] or not valid[last + 1]):
            last += 1
        parts = [t for t in range(token, last + 1) if valid[t]]
        tagged = [t for t in parts if owner[t] is not None]
        if tagged:
            if len({owner[t] for t in tagged}) > 1:
                votes: dict[str, float] = {}
                for t in tagged:
                    held = owner[t]
                    assert held is not None
                    votes[held] = votes.get(held, 0.0) + score[t]
                winner = max(votes, key=lambda label: votes[label])
                for t in tagged:
                    owner[t], score[t] = winner, likely[winner][t]
            label = owner[tagged[0]]
            at = [k for k, t in enumerate(parts) if owner[t] == label]
            for k in range(at[0], at[-1] + 1):
                owner[parts[k]] = owner[parts[k]] or label
            letters = [k for k, t in enumerate(parts) if _LETTER.search(w.text[slice(*w.chars[t])])]
            first, end = min([at[0], *letters[:1]]), max([at[-1], *letters[-1:]])
            if all(owner[parts[k]] in (None, label) for k in range(first, end + 1)):
                for k in range(first, end + 1):
                    owner[parts[k]] = label
        token = last + 1


def _labelled_runs(owner: Sequence[str | None], valid: Sequence[bool]) -> list[tuple[str, int, int]]:
    """(label, first token, last token) of neighbouring tokens with one label."""
    out: list[list[Any]] = []
    going = None
    for token, label in enumerate(owner):
        if not valid[token]:
            continue
        if label is not None and label == going:
            out[-1][2] = token
        elif label is not None:
            out.append([label, token, token])
        going = label
    return [tuple(run) for run in out]


def _bridged(
    found: Sequence[tuple[str, int, int]],
    likely: Mapping[str, Sequence[float]],
    of: Sequence[int],
    valid: Sequence[bool],
    least: float,
) -> list[tuple[str, int, int]]:
    out: list[list[Any]] = []
    for label, first, last in found:
        if out and out[-1][0] == label:
            gap = [t for t in range(out[-1][2] + 1, first) if valid[t]]
            between = {of[t] for t in gap if of[t] >= 0}
            if gap and len(between) <= 1 and all(likely[label][t] > least for t in gap if of[t] >= 0):
                out[-1][2] = last
                continue
        out.append([label, first, last])
    return [tuple(run) for run in out]


# -- one value ---------------------------------------------------------------------------------------------------------

_NUMBER = re.compile(r"\(?[-−+]?[$€£¥₹]?\d(?:[\d,.\u00a0\u202f\u2009'’]*\d)?%?\)?")
_TIME = re.compile(r"(?<![\d:])\d{1,3}(?::\d{2}){1,2}(?:[.,]\d{1,3})?(?:\s?[AaPp]\.?[Mm]\.?)?(?![\d:])")


def value(w: Words, p: Sequence[float], kind: str, locale: str | None, how: Mapping[str, Any]) -> Place | None:
    """Where the value stands: the likeliest token and its neighbours with at least "low". "nw": a blank never
    leads; "snap": "words" makes the words whole, "units" numbers, dates and times too."""
    text, low = w.text, float(how.get("low", 0.5))
    blank = [bool(how.get("nw")) and not text[a:b].strip() for a, b in w.chars]
    if all(blank):
        return None
    top = max((t for t in range(len(p)) if not blank[t]), key=lambda t: (p[t], -t))

    def goes_on(token: int, step: int) -> bool:
        while 0 <= token < len(p) and blank[token]:
            token += step
        return 0 <= token < len(p) and p[token] >= low

    first, end = top, top + 1
    while first > 0 and goes_on(first - 1, -1):
        first -= 1
    while end < len(p) and goes_on(end, 1):
        end += 1
    start, stop = trimmed(text, w.chars[first][0], w.chars[end - 1][1])
    if start >= stop:
        return None
    wider = [(start, stop)]
    if how.get("snap"):
        wider.append(_unmarked(text, wider[0], _widened(wider[0], words(text))))
    if how.get("snap") == "units":
        times, numbers = (
            [m.span() for m in _TIME.finditer(text)],
            [_bare(text, *m.span()) for m in _NUMBER.finditer(text)],
        )
        units = {"number": times + numbers, "date": dates(text), "text": times + dates(text) + numbers}.get(kind, [])
        wider.append(_unmarked(text, wider[0], _widened(wider[-1], units)))
    best = wider[-1]
    if kind in ("number", "date"):  # the widest one that still reads as a number or a date
        best = next(
            (place for place in reversed(wider) if normalize(kind, text[slice(*place)], locale) is not None), wider[0]
        )
    return best[0], best[0] + len(text[slice(*best)].rstrip(" \t\r\n"))


def _bare(text: str, start: int, end: int) -> Place:
    """A number without a bracket that has no partner."""
    if text[start] == "(" and text[end - 1] != ")":
        return start + 1, end
    return (start, end - 1) if text[end - 1] == ")" and text[start] != "(" else (start, end)


def _widened(place: Place, units: Sequence[Place]) -> Place:
    """The span with every unit it touches."""
    while True:
        start, end = place
        for a, b in units:
            if a < end and start < b:
                start, end = min(start, a), max(end, b)
        if (start, end) == place:
            return place
        place = start, end


def _unmarked(text: str, place: Place, wide: Place) -> Place:
    """The wider span without the marks it took in at its ends."""
    start, end = wide
    while end > place[1] and text[end - 1] in _MARKS:
        end -= 1
    while start < place[0] and text[start] in _MARKS:
        start += 1
    return start, end


# -- places in JSON ----------------------------------------------------------------------------------------------------

_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
_BLANKS = {"\\n", "\\r", "\\t", "\\f", "\\b"}
_SENTENCE = re.compile("[^\\n]*?(?:[。！？!?]|\\.(?=[ \\t\\r\\n]|\\Z)|\\n|\\Z)", re.DOTALL)


class Strings:
    """The strings of a JSON text. A state that is an object is read as JSON, and a span of tokens may begin inside an
    escape such as \\n or reach over a quote. `kept` moves it to where a caller can use it: inside one string, off the
    escapes, without blanks at its ends."""

    def __init__(self, text: str):
        self.text = text
        self.strings = [match.span(1) for match in _STRING.finditer(text)]
        self.within: dict[int, Place] = {}
        self.blank_from: dict[int, int] = {}
        self.blank_to: dict[int, int] = {}
        for match in _ESCAPE.finditer(text):
            first, last = match.span()
            self.within.update(dict.fromkeys(range(first + 1, last), (first, last)))
            if match[0] in _BLANKS:
                self.blank_from[first], self.blank_to[last] = last, first

    def kept(self, place: Sequence[int]) -> list[int] | None:
        start, end = place
        first, last = max(self.strings, key=lambda s: min(end, s[1]) - max(start, s[0]), default=(start, end))
        start, end = max(start, first), min(end, last)
        start = self.within.get(start, (start, start))[1]
        end = self.within.get(end, (end, end))[0]
        while start < end and (start in self.blank_from or self.text[start].isspace()):
            start = self.blank_from.get(start, start + 1)
        while end > start and (end in self.blank_to or self.text[end - 1].isspace()):
            end = self.blank_to.get(end, end - 1)
        return [start, end] if end > start else None

    def all_kept(self, places: Sequence[Sequence[int]]) -> list[list[int]]:
        return [place for place in map(self.kept, places) if place is not None]

    def said(self, place: Sequence[int]) -> str:
        """The string's own words there, not its JSON spelling."""
        text = self.text[slice(*place)]
        with contextlib.suppress(ValueError):
            text = str(json.loads(f'"{text}"'))
        return text


def sentences(text: str) -> list[Place]:
    """Where each sentence of ``text`` stands, without the blanks around it."""
    found = []
    for match in _SENTENCE.finditer(text):
        inner = match[0].strip(" \t\r\n")
        if inner:
            start = match.start() + match[0].index(inner)
            found.append((start, start + len(inner)))
    return found


def in_part(state: Any, part: str, places: Sequence[Place]) -> list[Place]:
    """Places in one string of a JSON object, moved to where they stand in the object's JSON text."""
    if not isinstance(state, Mapping):
        return list(places)
    shown = json.dumps(state, ensure_ascii=False)
    key, text = json.dumps(part, ensure_ascii=False) + ": ", state[part]
    base = shown.find(key + json.dumps(text, ensure_ascii=False)) + len(key) + 1

    def wide(s: str) -> int:
        return len(json.dumps(s, ensure_ascii=False)) - 2

    return [(base + wide(text[:a]), base + wide(text[:b])) for a, b in places]


# -- boxes -------------------------------------------------------------------------------------------------------------
DRAWS = 512


def _points() -> np.ndarray:
    """Fixed points that fill the four-dimensional cube evenly, so that a confidence is the same each time."""
    root = 1.0
    for _ in range(64):
        root = (1 + root) ** (1 / 5)
    steps = np.array([(1 / root) ** (d + 1) % 1 for d in range(4)])
    return np.asarray((0.5 + steps * np.arange(1, DRAWS + 1)[:, None]) % 1.0, dtype=np.float64)


POINTS = _points()


def box_of(
    edges: Sequence[Sequence[float]], calibration: Sequence[Sequence[float]] | None = None
) -> tuple[dict[str, float], float]:
    """The box as fractions of the picture's height and width, and its confidence. `edges`: top, bottom, left, right."""
    p = np.asarray(edges, dtype=np.float64)
    p = p / p.sum(1, keepdims=True)
    bins = p.shape[1]
    top, bottom, left, right = ((p @ np.arange(bins) + 0.5) / bins).tolist()
    top, bottom = _in_order(top, bottom, bins)
    left, right = _in_order(left, right, bins)
    raw = _confidence(p, top, bottom, left, right)
    return {"top": top, "bottom": bottom, "left": left, "right": right}, _calibrated(raw, calibration)


def _in_order(a: float, b: float, bins: int) -> tuple[float, float]:
    """Two edges that cross become one step wide around their middle."""
    if a < b:
        return a, b
    low = max(0.0, (a + b) / 2 - 0.5 / bins)
    high = min(1.0, (a + b) / 2 + 0.5 / bins)
    if low >= high:
        return (max(0.0, high - 1 / bins), high) if high >= 1 else (low, low + 1 / bins)
    return low, high


def _confidence(p: np.ndarray, top: float, bottom: float, left: float, right: float) -> float:
    bins, whole = p.shape[1], np.cumsum(p, 1)
    drawn = [(np.minimum(np.searchsorted(whole[d], POINTS[:, d]), bins - 1) + 0.5) / bins for d in range(4)]
    t, b, l, r = drawn  # noqa: E741  (the creator's names: top, bottom, left, right)
    shared = np.clip(np.minimum(b, bottom) - np.maximum(t, top), 0, None) * np.clip(
        np.minimum(r, right) - np.maximum(l, left), 0, None
    )
    area = np.clip(b - t, 0, None) * np.clip(r - l, 0, None)
    either = area + (bottom - top) * (right - left) - shared
    overlap = np.where(either > 0, shared / np.where(either > 0, either, 1.0), 0.0)
    return float(np.count_nonzero((t < b) & (l < r) & (overlap >= 0.5))) / DRAWS


def _calibrated(raw: float, calibration: Sequence[Sequence[float]] | None) -> float:
    """The confidence along the package's [raw, calibrated] points, straight between two of them and flat outside."""
    if not calibration:
        return raw
    if raw <= calibration[0][0]:
        return float(calibration[0][1])
    for (x0, y0), (x1, y1) in itertools.pairwise(calibration):
        if raw <= x1:
            return float(y0 if x1 == x0 else y0 + (y1 - y0) * (raw - x0) / (x1 - x0))
    return float(calibration[-1][1])
