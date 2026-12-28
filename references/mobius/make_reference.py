"""vllm-sr MOBIUS's reference answers, from vllm-sr's own code (modeling_mobius.py and the mobius_*.py files beside it,
shipped in the model repository).

Run it in an environment with torch==2.13.*, transformers>=5.17, tokenizers, numpy and pillow, never inside ippon:

    python -I make_reference.py --model path/to/mobius-1-flash \
        --requests ../requests/standard.json ../requests/mobius.json --out mobius-1-flash.json.gz

It loads the checkpoint with `MobiusModel.from_pretrained(folder, device_map="cpu", dtype=torch.float32)` and asks
every request with `decide`, the creator's whole interface. The creator's code reads the state once and every question
behind it (`Request.read`): a request's prompts are the state's tokens followed by each question's, in the order its
code reads them, and its input tokens are the usage it reports. Probabilities are written in the request's option
order (a noul as true, false); a set is written as ippon's answer to it, {"type": "set", "selected", "probabilities",
"threshold"}, from the creator's `sets` and `thresholds`. Then the same in bf16, the creator's own precision, for the
bound.

A request the creator refuses, or one with a question it answers with an error, is written with the creator's reason as
its "error": ippon refuses it. A choice given as a list of labels, which ippon takes as the map of those labels
without descriptions, is given to the creator's code as that map.

A request with media (its `images` and `videos`, files named under --media) is given to the creator's code as its
map of assets, as ippon places them (media/mobius.py): each medium under its anchor, `<image:N>` or `<video:N>`, a PDF
or a video by its bytes, and those a string state names nowhere put in front of it, each anchor and a space. Recorded
besides: each picture the creator's vision code reads, its size and the sha256 of its pixels (H x W x 3 uint8) as
`Eyes.resized` gives them, in the order it reads them; every prompt's (t, h, w) positions, the state's as
`mobius_vision.places` gives them and each question's after the state's last; and the creator's image token in
"media_format", where the prompts hold it once per row of a picture, and its video token, where they hold it once per
row of a track's moment.

A request with questions of the extensions (extract, span, verify, relation, box, track) loads them
(`from_pretrained(..., extensions=True)`) and is given its "roles". Its prompts are whole, from the first token the
creator's code reads for them: a read that goes on from an earlier one (a relation's types or a verify's answer between
the state and its questions, a box's or a track's questions behind the pictures) holds the earlier read's tokens in
front of its own. For each prompt it records too where its blocks end ("marks": what each block sees of itself in
both directions) and the adapter it is read with, its name and the first token it changes, or None ("adapters"). An
extension question's answer is written as ippon gives it, the creator's with its "spans" and "threshold" in it; the
bound counts its probabilities and its box's edges, which "typed_probabilities" names so they are held to it.
"""

from __future__ import annotations

import argparse
import base64
import gc
import gzip
import hashlib
import importlib
import json
import re
import sys
import tempfile
from pathlib import Path
from runpy import run_path
from typing import Any

# Load just the stdlib serializer without importing ippon or changing runtime module discovery.
dumps = run_path(str(Path(__file__).resolve().parents[2] / "src/ippon/_portable.py"))["dumps"]
PACKAGE = "mobius_remote"  # the name the model's folder is imported under: its files import one another relatively
MEDIA = "references/media"  # the media's directory, from the repository's root
ANCHOR = re.compile(r"<(image|audio|video):(\d+)>")
EXTENSIONS = ("extract", "span", "verify", "relation", "box", "track")
EDGES = ("top", "bottom", "left", "right")  # a box's, held to the bound as its probabilities are
PROBABILITIES = ("noul", "found", "confidence", "probability", "probabilities", "visible", *EDGES)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, type=Path, help="a downloaded MOBIUS checkpoint (its directory)")
    p.add_argument("--requests", required=True, type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--media", type=Path, default=Path(__file__).resolve().parents[2] / MEDIA)
    args = p.parse_args()
    root = args.model.expanduser().resolve()
    holder = tempfile.mkdtemp()
    (Path(holder) / PACKAGE).symlink_to(root, target_is_directory=True)
    sys.path.insert(0, holder)
    modeling = importlib.import_module(f"{PACKAGE}.modeling_mobius")
    request_code = importlib.import_module(f"{PACKAGE}.mobius_request")

    import torch

    vision_code = importlib.import_module(f"{PACKAGE}.mobius_vision")
    reads: list[dict[str, Any]] = []
    # by a read's past: all it holds, its marks, its positions and the first token an adapter changes (None: none)
    fronts: dict[int, tuple[list[int], list[int], Any, int | None]] = {}
    read, ask = request_code.Request.read, request_code.Request.ask

    def recorded(
        self: Any,
        front: Any,
        behind: Any = (),
        rows: Any = (),
        past: Any = None,
        pictures: Any = None,
        adapter: Any = None,
        adapt_from: int = 0,
    ) -> Any:
        lead, marks, before, start = fronts[id(past)] if past is not None else ([], [], None, None)
        places = vision_code.places(front, pictures.shapes, pictures.token) if pictures else None
        if places is None:
            places = torch.arange(len(front)).expand(3, -1)
        places = places + (past.position if past is not None else 0)
        whole = places if before is None else torch.cat([before, places], 1)
        found = read(self, front, behind, rows, past, pictures, adapter, adapt_from)
        if adapter is not None and start is None:  # adapt_from: the first of the layers it runs in
            start = 0 if past is None and adapt_from == 0 else len(lead)
        fronts[id(found[1])] = (lead + list(front), [*marks, len(lead) + len(front)], whole, start)
        reads.append(
            {
                "front": lead + list(front),
                "behind": behind,
                "marks": [*marks, len(lead) + len(front)],
                "places": whole,
                "adapter": None if adapter is None else [adapter, start],
            }
        )
        return found

    def asked(self: Any, past: Any, stretches: Any, rows: Any, adapter: str) -> Any:
        lead, marks, before, start = fronts[id(past)]
        first = len(lead) if start is None else start  # an own read's questions: changed from its first token on
        reads.append(
            {"front": lead, "behind": stretches, "marks": marks, "places": before, "adapter": [adapter, first]}
        )
        return ask(self, past, stretches, rows, adapter)

    request_code.Request.read, request_code.Request.ask = recorded, asked
    seen: list[dict[str, Any]] = []
    resized = vision_code.Eyes.resized

    def looked(self: Any, image: Any, least: int = 0) -> Any:
        pixels = resized(self, image, least)
        shown = pixels.permute(1, 2, 0).contiguous().numpy()
        seen.append({"size": list(shown.shape[:2]), "sha256": hashlib.sha256(shown.tobytes()).hexdigest()})
        return pixels

    vision_code.Eyes.resized = looked
    cases = [case for path in args.requests for case in json.loads(path.read_text())]
    extended = any(q["type"] in EXTENSIONS for case in cases for q in case["request"]["questions"].values())
    out: list[dict[str, Any]] = []
    for key, dtype in (("probabilities", torch.float32), ("probabilities_bf16", torch.bfloat16)):
        model = modeling.MobiusModel.from_pretrained(root, device_map="cpu", dtype=dtype, extensions=extended)
        for n, case in enumerate(cases):
            request = case["request"]
            reads.clear()
            fronts.clear()
            seen.clear()
            state, assets = placed(request, args.media)
            try:
                with torch.inference_mode():
                    response = model.decide(state, creators(request["questions"]), assets, request.get("roles"))
            except ValueError as error:  # mobius_media.MediaError: the whole request refused
                response = {"error": getattr(error, "reason", str(error))}
            refused = response.get("error") or next(
                (a["error"] for a in response["answers"].values() if "error" in a), None
            )
            if key == "probabilities":
                entry: dict[str, Any] = {"name": case["name"], "request": request}
                if refused:
                    entry["error"] = refused
                else:
                    asked = [(r, list(block)) for r in reads for block in r["behind"]]
                    entry["prompts"] = [r["front"] + block for r, block in asked]
                    entry["state_blocks"] = [r["marks"][0] for r, _ in asked]
                    if extended:
                        entry["marks"] = [r["marks"] for r, _ in asked]
                        entry["adapters"] = [r["adapter"] for r, _ in asked]
                    entry["input_tokens"] = response["usage"]["input_tokens"]
                    if seen:
                        entry["pictures"] = list(seen)
                        entry["positions"] = [
                            torch.cat(
                                [r["places"], int(r["places"].max()) + 1 + torch.arange(len(block)).expand(3, -1)], 1
                            ).tolist()
                            for r, block in asked
                        ]
                if case.get("media"):
                    entry["media"] = case["media"]
                out.append(entry)
            entry = out[n]
            if refused:
                continue
            plain, typed = answers(request["questions"], response)
            entry[key] = plain
            if typed:
                entry["answers" if key == "probabilities" else "answers_bf16"] = typed
            print(f"{key} {case['name']}: {entry['input_tokens']} tokens", flush=True)
        del model
        gc.collect()
    answered = [e for e in out if "error" not in e]
    distance = max(
        [
            abs(a - b)
            for e in answered
            for q in e["probabilities"]
            for a, b in zip(e["probabilities"][q], e["probabilities_bf16"][q], strict=True)
        ]
        + [d for e in answered for q in e.get("answers", {}) for d in apart(e["answers"][q], e["answers_bf16"][q])]
    )
    for e in answered:
        e.pop("answers_bf16", None)
    bound = max(0.01, round(distance + 5e-4, 4))
    config = json.loads((root / "decision_config.json").read_text())
    reference = {
        "schema": "ippon-reference/1",
        "adapter": "vllm-sr/mobius",
        "model": {"directory": root.name, "format_id": config.get("format_id"), "layout": config.get("layout")},
        "maker": {"code": "modeling_mobius.py", "device": "cpu", "dtype": "float32"},
        "bound": bound,
        "tokens_only": False,
        "requests": out,
    }
    if extended:
        reference["typed_probabilities"] = list(EDGES)
    if any(case.get("media") for case in cases):
        reference["media_format"] = {"directory": MEDIA, **media_tokens(root)}
    data = dumps(reference, ensure_ascii=False).encode()
    args.out.write_bytes(gzip.compress(data) if args.out.suffix == ".gz" else data)
    print(f"{len(out)} requests ({len(out) - len(answered)} refused) -> {args.out} (bound {bound})")


def media_tokens(root: Path) -> dict[str, int]:
    """The checkpoint's image and video tokens (config.json's image_token_id and video_token_id)."""
    config = json.loads((root / "config.json").read_text())
    return {"image_token": int(config["image_token_id"]), "video_token": int(config["video_token_id"])}


def apart(a: Any, b: Any, key: str | None = None) -> list[float]:
    """How far apart two typed answers' probabilities and box edges lie (`PROBABILITIES`), where their shapes agree."""
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        return [d for k in a for d in apart(a[k], b[k], k if key not in PROBABILITIES else key)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for x, y in zip(a, b, strict=True) for d in apart(x, y, key)]
    real = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
    return [abs(a - b)] if real and key in PROBABILITIES else []


def placed(request: dict[str, Any], media: Path) -> tuple[Any, dict[str, Any] | None]:
    """The state and the map of assets the creator's code is given for a request (the module's docstring)."""
    state = request.get("state")
    named = [(f"<image:{i}>", n) for i, n in enumerate(request.get("images") or (), 1)]
    named += [(f"<video:{i}>", n) for i, n in enumerate(request.get("videos") or (), 1)]
    if not named:
        return state, None
    found = {f"<{kind}:{n}>" for text in strings(state) for kind, n in ANCHOR.findall(text)}
    unnamed = [anchor for anchor, _ in named if anchor not in found]
    if unnamed and isinstance(state, str):
        state = " ".join(unnamed) + (" " + state if state else "")
    assets = {}
    for anchor, name in named:
        data = (media / name).read_bytes()
        kind = "pdf" if b"%PDF-" in data[:1024] else "video" if anchor.startswith("<video") else "image"
        assets[anchor] = {"type": kind, "data_base64": base64.b64encode(data).decode()}
    return state, assets


def strings(value: Any) -> list[str]:
    """A state's strings in reading order, its keys left out."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return []


def creators(questions: dict[str, Any]) -> dict[str, Any]:
    """The questions as the creator's code takes them: a choice's list of labels as the map of them, undescribed."""
    return {
        name: {**q, "criteria": dict.fromkeys(q["criteria"])}
        if q.get("type") == "choice" and isinstance(q.get("criteria"), list)
        else q
        for name, q in questions.items()
    }


def answers(questions: dict[str, Any], response: dict[str, Any]) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Each core question's probabilities in its option order (a noul's true then false), and each set's and each
    extension question's answer as ippon gives it."""
    plain: dict[str, list[float]] = {}
    typed: dict[str, Any] = {}
    for name, q in questions.items():
        kind = q["type"]
        if kind == "set":
            found = response["sets"][name]
            typed[name] = {"type": "set", **found, "threshold": response["thresholds"][name]}
            continue
        if kind in EXTENSIONS:
            typed[name] = dict(response["answers"][name])
            if name in response.get("spans", {}):
                typed[name]["spans"] = response["spans"][name]
            if name in response.get("thresholds", {}):
                typed[name]["threshold"] = response["thresholds"][name]
            continue
        got = response["answers"][name]
        if kind == "noul":
            plain[name] = [got["noul"], 1 - got["noul"]]
        else:
            plain[name] = [float(x) for x in got["probabilities"].values()]
    return plain, typed


if __name__ == "__main__":
    main()
