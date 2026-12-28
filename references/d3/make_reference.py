"""vllm-sr d3's reference answers, from vllm-sr's own runtime (d3_runtime.py, shipped in the model repository).

Run it in an environment with torch and transformers>=5.17, never inside ippon:

    python -I make_reference.py --model path/to/d3-mini --requests ../requests/standard.json \
        --out d3-mini.json.gz [--tokens-only]

It loads the checkpoint with `d3_runtime.D3(root, device="cpu")`, takes every request's token ids from
`D3.prepare` (the creator's chat template and format), and scores them with `D3.run` with the backbone in fp32
(and again in bf16, the runtime's own precision, for the bound). Probabilities are written in the request's
option order (a noul as true, false). A prefix_bidir checkpoint (d3.1) also records each prompt's state block
(`state_blocks`), and its input tokens count the block once, as the runtime's usage does.

For additional cases at an already established bound, use --fp32-only --bound VALUE. This does not fit a new
bound to the new cases. --only selects case names without changing their requests.

A quantized build (vllm-sr's d3.1-nano FP8 and INT4, compressed-tensors) loads as the creator's `d3q.load.load_d3`
loads it: its `d3q.kernels.load_backbone` keeps the weights compressed and puts its `Int4Linear` and `Float8Linear`
layers in. Those call two Triton kernels, which need a CUDA or ROCm card, so on the CPU each is the same arithmetic in
torch: an INT4 weight unpacked as ((step - 8) - (zero - 8)) x scale in fp32 and stored in bf16, as `_unpack_int4`
stores it; FP8 activations brought to e4m3 per row at max(|row|, 1e-12) / 448, as `_quantize_rows` does, and
multiplied by the e4m3 weights with both scales applied after, as `torch._scaled_mm` applies them. Needs
compressed-tensors (0.19.0, the version its config names).
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import math
import sys
import types
from pathlib import Path
from runpy import run_path
from typing import Any

# Load just the stdlib serializer without importing ippon or changing runtime module discovery.
dumps = run_path(str(Path(__file__).resolve().parents[2] / "src/ippon/_portable.py"))["dumps"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, type=Path, help="a downloaded d3 checkpoint (its directory)")
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tokens-only", action="store_true")
    p.add_argument("--fp32-only", action="store_true", help="keep the established bound; omit a new bf16 run")
    p.add_argument("--bound", type=float, default=0.01, help="established bound with --fp32-only")
    p.add_argument("--only", nargs="*", help="request names to run")
    args = p.parse_args()
    if not math.isfinite(args.bound) or args.bound <= 0:
        p.error("--bound must be finite and positive")
    root = args.model.expanduser()
    sys.path.insert(0, str(root))
    runtime = importlib.import_module("d3_runtime")

    import torch

    if "quantization_config" in json.loads((root / "config.json").read_text()):
        quantized(runtime, root)
    d3 = runtime.D3(root, device="cpu", batch_size=1)
    cases = json.loads(args.requests.read_text())
    if args.only:
        if missing := set(args.only) - {c["name"] for c in cases}:
            p.error(f"unknown request names: {sorted(missing)}")
        cases = [c for c in cases if c["name"] in args.only]
    if not cases:
        p.error("no matching requests")

    def order(question: dict[str, Any], probs: list[float]) -> list[float]:
        return [probs[1], probs[0]] if question["type"] == "noul" else probs

    out = []
    for case in cases:
        request = case["request"]
        prepared = d3.prepare(request.get("state"), request["questions"])
        if prepared.errors:
            continue  # a request the model refuses is not a reference case
        prompts = [prepared.sequences[k] for k in prepared.keys]
        entry = {"name": case["name"], "request": request, "prompts": prompts}
        states = getattr(prepared, "states", None)  # prefix_bidir (d3.1): each prompt's state block, counted once
        if states:
            blocks = [states[k] for k in prepared.keys]
            entry["state_blocks"] = blocks
            entry["input_tokens"] = blocks[0] + sum(len(t) - b for t, b in zip(prompts, blocks, strict=True))
        else:
            entry["input_tokens"] = sum(len(t) for t in prompts)
        out.append(entry)
    if not out:
        p.error("the creator refused every request")
    precisions = [] if args.tokens_only else [("probabilities", torch.float32), ("probabilities_bf16", torch.bfloat16)]
    if args.fp32_only and not args.tokens_only:
        precisions = [("probabilities", torch.float32)]
    for key, dtype in precisions:
        d3.backbone.to(dtype)
        with torch.inference_mode():
            for entry in out:
                request = entry["request"]
                probabilities, _ = d3.run(d3.prepare(request.get("state"), request["questions"]))
                entry[key] = {
                    q: order(request["questions"][q], [float(x) for x in probabilities[q]])
                    for q in request["questions"]
                }
                print(f"{key} {entry['name']}: {entry['input_tokens']} tokens", flush=True)
    bound = args.bound if args.fp32_only else 0.01
    if precisions and not args.fp32_only:
        distance = max(
            abs(a - b)
            for e in out
            for q in e["probabilities"]
            for a, b in zip(e["probabilities"][q], e["probabilities_bf16"][q], strict=True)
        )
        bound = max(0.01, round(distance + 5e-4, 4))
    config = json.loads((root / "decision_config.json").read_text())
    reference = {
        "schema": "ippon-reference/1",
        "adapter": "vllm-sr/d3",
        "model": {"directory": root.name, "base_model": config.get("base_model")},
        "maker": {"code": "d3_runtime.py", "device": "cpu", "dtype": "float32"},
        "bound": bound,
        "tokens_only": not precisions,
        "requests": out,
    }
    data = dumps(reference, ensure_ascii=False).encode()
    args.out.write_bytes(gzip.compress(data) if args.out.suffix == ".gz" else data)
    print(f"{len(out)} requests -> {args.out} (bound {bound}{', tokens only' if not precisions else ''})")


def quantized(runtime: Any, root: Path) -> None:
    """The creator's quantized load (d3q/load.py) on the CPU: its loader and layers, each Triton kernel as torch."""
    import torch

    language = types.SimpleNamespace(constexpr=Any)  # what the kernels' signatures name, never run
    stubs = {"triton": types.SimpleNamespace(jit=lambda f: f, language=language), "triton.language": language}
    sys.modules.update(stubs)  # type: ignore[arg-type]
    try:
        kernels = importlib.import_module("d3q.kernels")
    finally:  # gone again before transformers looks for Triton
        for name in stubs:
            del sys.modules[name]

    def unpacked(self: Any) -> Any:  # _unpack_int4
        rows, words = self.weight_packed.shape
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        steps = ((self.weight_packed[:, :, None] >> shifts) & 0xF).reshape(rows, words * 8).float() - 8
        scale = self.weight_scale.float().repeat_interleave(self.group_size, dim=1)
        if self.weight_zero_point is not None:
            zeros = (self.weight_zero_point[:, None, :] >> shifts[None, :, None]) & 0xF
            zeros = zeros.reshape(-1, self.weight_scale.shape[1])[:rows].float() - 8
            steps = steps - zeros.repeat_interleave(self.group_size, dim=1)
        return (steps * scale).to(torch.bfloat16)

    def fp8_init(self: Any, weight: Any, scale: Any, in_features: int, out_features: int, bias: Any = None) -> None:
        torch.nn.Module.__init__(self)
        self.in_features, self.out_features, self.bias = in_features, out_features, bias
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", scale.float().reshape(out_features, 1).t().contiguous())

    def fp8_forward(self: Any, x: Any) -> Any:  # _quantize_rows, then the scaled product
        shape, fmax = x.shape, torch.finfo(torch.float8_e4m3fn).max
        rows = x.reshape(-1, shape[-1]).float()
        s = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / fmax
        q = (rows * (1.0 / s)).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
        out = (q.float() @ self.weight.float().t()) * s * self.weight_scale.float()
        out = out.to(x.dtype) if self.bias is None else out.to(x.dtype) + self.bias
        return out.reshape(*shape[:-1], self.out_features)

    kernels.Int4Linear.unpacked = unpacked
    kernels.Float8Linear.__init__, kernels.Float8Linear.forward = fp8_init, fp8_forward
    importlib.import_module("d3q.load")  # the creator's own: it puts the quantized backbone in place of the runtime's

    class QuantizedBackbone:  # as load_d3 does
        @staticmethod
        def from_pretrained(folder: str, **options: Any) -> Any:
            options.pop("device_map", None)
            return kernels.load_backbone(folder, device="cpu", **options)

    runtime.backbone_class = lambda kind: QuantizedBackbone


if __name__ == "__main__":
    main()
