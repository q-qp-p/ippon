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
"""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib
import json
import sys
import tempfile
from pathlib import Path
from runpy import run_path
from typing import Any

# Load just the stdlib serializer without importing ippon or changing runtime module discovery.
dumps = run_path(str(Path(__file__).resolve().parents[2] / "src/ippon/_portable.py"))["dumps"]
PACKAGE = "mobius_remote"  # the name the model's folder is imported under: its files import one another relatively


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, type=Path, help="a downloaded MOBIUS checkpoint (its directory)")
    p.add_argument("--requests", required=True, type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    root = args.model.expanduser().resolve()
    holder = tempfile.mkdtemp()
    (Path(holder) / PACKAGE).symlink_to(root, target_is_directory=True)
    sys.path.insert(0, holder)
    modeling = importlib.import_module(f"{PACKAGE}.modeling_mobius")
    request_code = importlib.import_module(f"{PACKAGE}.mobius_request")

    import torch

    reads: list[tuple[list[int], list[list[int]]]] = []
    read = request_code.Request.read

    def recorded(self: Any, front: Any, behind: Any = (), *rest: Any, **named: Any) -> Any:
        reads.append((list(front), [list(b) for b in behind]))
        return read(self, front, behind, *rest, **named)

    request_code.Request.read = recorded
    cases = [case for path in args.requests for case in json.loads(path.read_text())]
    out: list[dict[str, Any]] = []
    for key, dtype in (("probabilities", torch.float32), ("probabilities_bf16", torch.bfloat16)):
        model = modeling.MobiusModel.from_pretrained(root, device_map="cpu", dtype=dtype, extensions=False)
        for n, case in enumerate(cases):
            request = case["request"]
            reads.clear()
            try:
                with torch.inference_mode():
                    response = model.decide(request.get("state"), creators(request["questions"]))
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
                    entry["prompts"] = [front + block for front, behind in reads for block in behind]
                    entry["state_blocks"] = [len(front) for front, behind in reads for _ in behind]
                    entry["input_tokens"] = response["usage"]["input_tokens"]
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
        + [
            abs(e["answers"][q]["probabilities"][o] - e["answers_bf16"][q]["probabilities"][o])
            for e in answered
            for q in e.get("answers", {})
            for o in e["answers"][q]["probabilities"]
        ]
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
    data = dumps(reference, ensure_ascii=False).encode()
    args.out.write_bytes(gzip.compress(data) if args.out.suffix == ".gz" else data)
    print(f"{len(out)} requests ({len(out) - len(answered)} refused) -> {args.out} (bound {bound})")


def creators(questions: dict[str, Any]) -> dict[str, Any]:
    """The questions as the creator's code takes them: a choice's list of labels as the map of them, undescribed."""
    return {
        name: {**q, "criteria": dict.fromkeys(q["criteria"])}
        if q.get("type") == "choice" and isinstance(q.get("criteria"), list)
        else q
        for name, q in questions.items()
    }


def answers(questions: dict[str, Any], response: dict[str, Any]) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Each core question's probabilities in its option order (a noul's true then false), and each set's answer as
    ippon gives it."""
    plain: dict[str, list[float]] = {}
    typed: dict[str, Any] = {}
    for name, q in questions.items():
        kind = q["type"]
        if kind == "set":
            found = response["sets"][name]
            typed[name] = {"type": "set", **found, "threshold": response["thresholds"][name]}
            continue
        got = response["answers"][name]
        if kind == "noul":
            plain[name] = [got["noul"], 1 - got["noul"]]
        else:
            plain[name] = [float(x) for x in got["probabilities"].values()]
    return plain, typed


if __name__ == "__main__":
    main()
