"""NVIDIA ModelOpt and compressed-tensors checkpoints (`quantization_config.quant_method` "modelopt" or
"compressed-tensors"), read as the MLX packings they are.

ModelOpt stores an NVFP4 matrix as e2m1 codes two to a byte (the even element in the low nibble), one e4m3 scale per
16 and an fp32 multiplier per tensor (`weight_scale_2`). MLX's NVFP4 is those bytes read four to a uint32, with the
multiplier ippon applies to Ollama's builds. An FP8 matrix is e4m3 values with one fp32 scale per tensor: MLX's MXFP8
with every group scale 1 (e8m0 127) and that scale as the multiplier. So a load renames and reinterprets bytes and
changes no value. The activation scales (`input_scale`) are left out: ippon multiplies fp16 or bf16 activations by the
quantized weights, where NVIDIA's NVFP4 serving on Blackwell quantizes the activations too.

A compressed-tensors build names its matrices only by patterns, so its stored tensors name them. Its FP8
("float-quantized", strategy "channel": vllm-sr's MOBIUS-1 Flash FP8) is e4m3 values with one scale per row: MLX's
MXFP8 with unit group scales and that scale as a multiplier per row, as ippon's kernels apply one to joined
projections. Its INT4 ("pack-quantized", in groups: MOBIUS-1 Flash INT4, d3.1-nano INT4) is int32 words of eight
4-bit steps, the first in the low bits, and a scale per group, a weight being (step - zero) x scale: MLX's affine
4-bit packing with those words as uint32, those scales and biases of -zero x scale. A symmetric build's zero is 8;
one with zero points stores them as int32 words too, a group's for eight rows in one word, the first row's in the
low bits.

`quantization` gives the per-matrix entries `quantization.Quantization.read` takes; `plan` maps stored tensors (from
their headers, or the arrays MLX loaded) to the names, dtypes and shapes ippon reads, which `Weights.modelopt` applies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from .errors import UnsupportedModel
from .quantization import SCALE_2, biases_of, scales_of
from .safetensors import COMPUTED, Tensor

FORMATS = {
    "NVFP4": {"mode": "nvfp4", "bits": 4, "group_size": 16},
    "FP8": {"mode": "mxfp8", "bits": 8, "group_size": 32},
}
UNIT_SCALE = 127  # e8m0's 2^0: an MXFP8 group scale of 1, an FP8 tensor's own scale being its multiplier
E4M3 = ("F8_E4M3", "U8")  # e4m3 bytes as a header names them, and as MLX loads them
LEFT_OUT = ".input_scale"  # the activations' scales, for serving that quantizes them
CHANNEL = {**FORMATS["FP8"], "global_scale_convention": "multiplier"}  # an FP8 matrix with a scale per row
PACKED = ".weight_packed"  # a compressed-tensors INT4 matrix's int32 words
ZEROS = ".weight_zero_point"  # and its zero points, in a build that isn't symmetric
INT4_GROUPS = (32, 64, 128)  # the affine groups MLX reads


def configured(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A config's ModelOpt or compressed-tensors quantization, None when it has neither."""
    found = config.get("quantization_config")
    methods = ("modelopt", "compressed-tensors")
    return found if isinstance(found, Mapping) and found.get("quant_method") in methods else None


def quantization(found: Mapping[str, Any]) -> dict[str, Any]:
    """Each quantized matrix's MLX packing, by its name without `.weight`, from a mixed-precision export's
    `quantized_layers`; a compressed-tensors build's one packing for all of them (`compressed`); UnsupportedModel for
    another layout."""
    if found.get("quant_method") == "compressed-tensors":
        return compressed(found)
    layers = found.get("quantized_layers")
    if found.get("quant_algo") != "MIXED_PRECISION" or not isinstance(layers, Mapping):
        raise UnsupportedModel(f"ModelOpt {found.get('quant_algo')!r}: ippon reads mixed-precision exports")
    if found.get("kv_cache_quant_algo") is not None:
        raise UnsupportedModel(f"ModelOpt KV cache in {found['kv_cache_quant_algo']}: ippon keeps it in fp16 or bf16")
    entries = {}
    for name, layer in layers.items():
        algo = layer.get("quant_algo") if isinstance(layer, Mapping) else None
        if algo not in FORMATS or (algo == "NVFP4" and layer.get("group_size") != 16):
            raise UnsupportedModel(f"{name}: ModelOpt {layer!r} (ippon reads NVFP4 in groups of 16 and FP8)")
        entries[name] = {**FORMATS[algo], "global_scale_convention": "multiplier"}
    return entries


def compressed(found: Mapping[str, Any]) -> dict[str, Any]:
    """A compressed-tensors config's one MLX packing for every matrix it quantizes: FP8 with one static scale per row
    (`CHANNEL`), its activations unquantized or brought to e4m3 per token as each call reads them, or INT4 in groups
    of 32, 64 or 128 (affine 4-bit), with or without zero points, its activations unquantized; UnsupportedModel for
    another scheme."""
    groups = found.get("config_groups")
    schemes = list(groups.values()) if isinstance(groups, Mapping) else []
    form, packings = found.get("format"), []
    for scheme in schemes:
        weights, inputs = scheme.get("weights") or {}, scheme.get("input_activations")
        if form == "float-quantized":
            fp8 = {"num_bits": 8, "type": "float", "symmetric": True}
            wanted = {**fp8, "strategy": "channel", "dynamic": False}
            inputs_read = inputs is None or all(inputs.get(k) == v for k, v in {**fp8, "strategy": "token"}.items())
            packing = dict(CHANNEL)
        else:  # actorder would add a permutation of the columns, which MLX's packing has no place for
            wanted = {"num_bits": 4, "type": "int", "strategy": "group", "dynamic": False}
            inputs_read = (
                inputs is None and weights.get("actorder") is None and weights.get("symmetric") in (True, False)
            )
            packing = {"mode": "affine", "bits": 4, "group_size": weights.get("group_size")}
        if (
            form not in ("float-quantized", "pack-quantized")
            or any(weights.get(k) != v for k, v in wanted.items())
            or not inputs_read
            or scheme.get("output_activations") is not None
            or (form == "pack-quantized" and packing["group_size"] not in INT4_GROUPS)
        ):
            raise UnsupportedModel(
                f"compressed-tensors {form!r} {scheme!r}: ippon reads FP8 with one scale per row, and INT4 in "
                "groups of 32, 64 or 128"
            )
        packings.append(packing)
    if not packings or found.get("kv_cache_scheme") is not None or any(p != packings[0] for p in packings):
        raise UnsupportedModel(
            "compressed-tensors: ippon reads one packing for every quantized matrix, with the KV cache in fp16 or bf16"
        )
    return packings[0]


@dataclass(frozen=True)
class Step:
    """One tensor as ippon reads it: its name, dtype and shape, and the stored tensor it is (None: made here, an FP8
    matrix's unit group scales), or what makes an INT4 matrix's biases from its scales: `times` them (-8, a
    symmetric build's), or minus its stored `zeros` times them."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    source: str | None
    times: float | None = None
    zeros: str | None = None


def plan(found: Sequence[Tensor], layers: Mapping[str, Mapping[str, Any]]) -> list[Step]:
    """The tensors ippon reads from a ModelOpt checkpoint's `found` (headers or loaded arrays), its quantized matrices
    (`quantization`) packed as MLX packs them; UnsupportedModel for a matrix whose tensors don't match its format."""
    by_name = {t.name: t for t in found}
    if "mode" in layers:  # compressed-tensors: one packing, for every set of INT4 words or e4m3 weight stored
        packing = cast(Mapping[str, Any], layers)
        if packing["mode"] == "affine":
            bases = [t.name.removesuffix(PACKED) for t in found if t.name.endswith(PACKED)]
            if len({base + ZEROS in by_name for base in bases}) > 1:
                raise UnsupportedModel("compressed-tensors INT4: some matrices have zero points and some do not")
        else:
            bases = [t.name.removesuffix(".weight") for t in found if t.dtype in E4M3]
        layers = dict.fromkeys(bases, packing)
    steps, taken = [], set()
    for base, spec in layers.items():
        if spec["mode"] == "affine":
            int4 = packed_int4(base, spec["group_size"], by_name)
            steps += int4
            taken |= {name for s in int4 for name in (s.source, s.zeros) if name} | {base + ".weight_shape"}
            continue
        weight, scale = by_name.get(base + ".weight"), by_name.get(base + ".weight_scale")
        if weight is None and scale is None:
            continue  # in another file than those read
        if weight is None or scale is None or len(weight.shape) != 2 or weight.dtype not in E4M3:
            raise UnsupportedModel(f"{base}: a ModelOpt {spec['mode']} matrix needs a 2-D byte weight and its scale")
        rows, width = weight.shape
        name = base + ".weight"
        if spec["mode"] == "nvfp4":
            multiplier = by_name.get(base + ".weight_scale_2")
            if width % 8 or scale.dtype not in E4M3 or scale.shape != (rows, width // 8) or multiplier is None:
                raise UnsupportedModel(f"{base}: NVFP4 needs a width in 16s, e4m3 scales per 16 and a weight_scale_2")
            groups = Step(scales_of(name), "U8", scale.shape, scale.name)
        else:
            multiplier, scale_name = scale, None
            per_row = layers[base] == CHANNEL and scale.shape == (rows, 1) and scale.dtype in COMPUTED
            if not (per_row or (scale.dtype == "F32" and scale.shape in ((), (1,)))) or width % 32:
                raise UnsupportedModel(
                    f"{base}: FP8 needs one fp32 scale per tensor, or one per row, and a width in 32s"
                )
            groups = Step(scales_of(name), "U8", (rows, width // 32), scale_name)
        if multiplier.shape != (rows, 1) and (multiplier.dtype != "F32" or multiplier.shape not in ((), (1,))):
            raise UnsupportedModel(f"{base}: a per-tensor multiplier must be one fp32 value")
        steps += [
            Step(name, "U32", (rows, width // 4), weight.name),
            groups,
            Step(name + SCALE_2, "F32", multiplier.shape, multiplier.name),
        ]
        taken |= {weight.name, scale.name, multiplier.name}
    for t in found:
        if t.name in taken or t.name.endswith(LEFT_OUT):
            continue
        if t.dtype in E4M3:
            raise UnsupportedModel(f"{t.name}: a ModelOpt {t.dtype} tensor outside its quantized_layers")
        steps.append(Step(t.name, t.dtype, t.shape, t.name))
    return steps


def packed_int4(base: str, group: int, by_name: Mapping[str, Tensor]) -> list[Step]:
    """A compressed-tensors INT4 matrix as MLX's affine 4-bit packing: its int32 words as uint32 (both put a word's
    first step in its low bits), its scales, and biases of minus its zero points times them (8 in a symmetric build);
    UnsupportedModel when its tensors don't match."""
    packed, scale, zeros = by_name.get(base + PACKED), by_name.get(base + ".weight_scale"), by_name.get(base + ZEROS)
    if (
        packed is None
        or scale is None
        or packed.dtype != "I32"
        or len(packed.shape) != 2
        or scale.dtype not in COMPUTED
        or (packed.shape[1] * 8) % group
        or scale.shape != (packed.shape[0], packed.shape[1] * 8 // group)
    ):
        raise UnsupportedModel(f"{base}: INT4 needs 2-D int32 words and a floating-point scale per {group} weights")
    rows, groups = scale.shape
    if zeros is not None and (zeros.dtype != "I32" or zeros.shape != (-(-rows // 8), groups)):
        raise UnsupportedModel(f"{base}: INT4 zero points need int32 words of eight rows' 4-bit zeros per group")
    name = base + ".weight"
    biases = (
        Step(biases_of(name), scale.dtype, scale.shape, scale.name, times=-8.0)
        if zeros is None
        else Step(biases_of(name), scale.dtype, scale.shape, scale.name, zeros=zeros.name)
    )
    return [
        Step(name, "U32", packed.shape, packed.name),
        Step(scales_of(name), scale.dtype, scale.shape, scale.name),
        biases,
    ]


def headers(found: Sequence[Tensor], layers: Mapping[str, Mapping[str, Any]]) -> list[Tensor]:
    """The headers of the tensors ippon reads (`plan`), as admission and `quantization.inspect` count them."""
    return [Tensor(s.name, s.dtype, s.shape) for s in plan(found, layers)]
