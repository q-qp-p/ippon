"""The requests vllm-sr MOBIUS's extension reference is made on: python3 make_mobius_extensions.py >
mobius-extensions.json

Deterministic. Each of the six extensions (extract, span, verify, relation, box, track) on its own and beside others:
span and extract, which share an adapter and its place, in one read with a core question; a relation beside core
questions, whose list stands in front of the state; an entity given by its place; values in German; span over keys of
an object state; verify reading an answer against its context by the state's roles; an extract from a PDF's text layer;
a span on a text with a picture in front of it; a box on a photo and on a scanned PDF page; tracks at 2 and 4 frames a
second, one over a 20 s clip that takes two windows, and a box at a moment of a video. And requests the creator
refuses: a box without a picture, verify without roles, over naming a key the state lacks, an entity whose place does
not hold its text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MEDIA = Path(__file__).resolve().parents[1] / "media"
CURIE = (
    "Marie Curie was born in Warsaw, the capital of Poland. She moved to Paris in 1891 and won the Nobel Prize in "
    "Physics in 1903 with Pierre Curie."
)
INVOICE = "Invoice 2209 from Acme GmbH. Total: 1.234,50 EUR, due on 16. März 2026. Contact: Jana Novak."
DOCS = (
    "The Eiffel Tower was completed in 1889 for the World's Fair. It is 330 metres tall and stands on the Champ de "
    "Mars in Paris."
)


def noul(text: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": text}


def case(name: str, body: dict[str, Any]) -> dict[str, Any]:
    named = list(dict.fromkeys([*body.get("images", ()), *body.get("videos", ())]))
    found = {"name": name, "request": body}
    if named:
        found["media"] = [{"name": n, "sha256": hashlib.sha256((MEDIA / n).read_bytes()).hexdigest()} for n in named]
    return found


def requests() -> list[dict[str, Any]]:
    people = {
        "type": "span",
        "instructions": "Mark the names.",
        "criteria": {"person": "a person's name", "company": None},
    }
    verify = {"type": "verify"}
    roles = {"question": "user", "docs": "context", "answer": "answer"}
    return [
        case("relation", {"state": CURIE, "questions": {
            "born": {"type": "relation", "head": "Marie Curie", "tail": "Warsaw"},
            "capital": {"type": "relation", "head": "Warsaw", "tail": "Poland"},
            "prize": {"type": "relation", "head": {"text": "Marie Curie", "start": 0, "end": 11},
                      "tail": "Nobel Prize in Physics"},
        }}),
        case("relation-beside-core", {"state": CURIE, "questions": {
            "science": noul("Is this about a scientist?"),
            "field": {"type": "choice", "instructions": "Which field?", "criteria": ["physics", "music", "law"]},
            "moved": {"type": "relation", "head": "Marie Curie", "tail": "Paris"},
        }}),
        case("span-threshold", {"state": INVOICE, "questions": {"people": {**people, "threshold": 0.3}}}),
        case("extract-values", {"state": INVOICE, "questions": {
            "total": {"type": "extract", "instructions": "What is the total?", "value": "number", "locale": "de"},
            "due": {"type": "extract", "instructions": "When is it due?", "value": "date", "locale": "de"},
            "contact": {"type": "extract", "instructions": "Who is the contact?", "value": "text"},
            "tax": {"type": "extract", "instructions": "What is the VAT number?"},
        }}),
        case("span-extract-and-core", {"state": INVOICE, "questions": {
            "invoice": noul("Is this an invoice?"),
            "people": people,
            "total": {"type": "extract", "instructions": "What is the total?", "value": "number", "locale": "de"},
        }}),
        case("span-over", {
            "state": {"from": "Jana Novak", "notes": "Please call Peter Brandt at Acme GmbH before Friday."},
            "questions": {"named": {**people, "over": ["notes"]}},
        }),
        case("verify-unsupported", {
            "state": {"question": "When was the Eiffel Tower finished?", "docs": DOCS,
                      "answer": "It was finished in 1889 and is 450 metres tall."},
            "roles": roles, "questions": {"v": verify},
        }),
        case("verify-supported", {
            "state": {"question": "Where is the Eiffel Tower?", "docs": DOCS,
                      "answer": "It stands on the Champ de Mars in Paris."},
            "roles": roles, "questions": {"v": {**verify, "threshold": 0.4}, "polite": noul("Is the answer polite?")},
        }),
        case("extract-from-pdf", {
            "state": "A customer's letter: <image:1>", "images": ["pdfs/notice-2-pages.pdf"],
            "questions": {
                "order": {"type": "extract", "instructions": "What is the order number?", "value": "number"},
                "signed": {"type": "extract", "instructions": "Who signed the letter?"},
            },
        }),
        case("span-beside-a-picture", {
            "state": "Jana Novak sent this photo from Yellowstone.", "images": ["images/bison.jpg"],
            "questions": {"animal": noul("Is there an animal?"), "people": people},
        }),
        case("box-and-core", {
            "state": "A photo: <image:1>", "images": ["images/bison.jpg"],
            "questions": {"animal": noul("Is there an animal?"), "where": {"type": "box", "instructions": "the bison"}},
        }),
        case("box-on-a-scanned-page", {
            "state": "<image:1>", "images": ["pdfs/scan-1-page.pdf"],
            "questions": {"stamp": {"type": "box", "instructions": "the red circle"}},
        }),
        case("track-and-box-at", {
            "state": "The clip: <video:1>", "videos": ["videos/ball-h264-320x240-24fps-3s.mp4"],
            "questions": {
                "ball": {"type": "track", "instructions": "the ball"},
                "fast": {"type": "track", "instructions": "the ball", "rate": 2},
                "then": {"type": "box", "instructions": "the ball", "at": 1.0},
                "moving": noul("Does something move?"),
            },
        }),
        case("track-two-windows", {
            "state": {"clip": "<video:1>", "note": "A bar crosses the frame."},
            "videos": ["videos/bar-h264-1280x720-29.97fps-20s.mp4"],
            "questions": {"bar": {"type": "track", "instructions": "the bar"}},
        }),
        case("box-without-a-picture", {"state": CURIE, "questions": {
            "where": {"type": "box", "instructions": "Warsaw"},
        }}),
        case("verify-without-roles", {"state": {"docs": DOCS, "answer": "It is 330 metres tall."}, "questions": {
            "v": verify,
        }}),
        case("over-a-missing-key", {"state": {"notes": "Call Peter."}, "questions": {
            "named": {**people, "over": ["body"]},
        }}),
        case("entity-out-of-place", {"state": CURIE, "questions": {
            "born": {"type": "relation", "head": {"text": "Marie Curie", "start": 3, "end": 14}, "tail": "Warsaw"},
        }}),
    ]  # fmt: skip


if __name__ == "__main__":
    print(json.dumps(requests(), indent=1, ensure_ascii=False))
