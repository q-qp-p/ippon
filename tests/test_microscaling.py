"""Published floating-point encodings remain packed through linear, embedding and mixed projection paths."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from helpers import assert_mlx_equal
from ippon import Decider, admission, locate, modelopt
from ippon.errors import InsufficientMemory, UnsupportedModel
from ippon.model_dir import ModelDir
from ippon.quant import JoinedMatrix, JoinedStacked, QuantizedMatrix, Stacked, arrays, concat, mm, rows
from ippon.quantization import inspect as quantization_formats
from ippon.safetensors import Tensor
from ippon.weights import Weights

FORMATS = [("mxfp8", 8, 32), ("nvfp4", 4, 16), ("mxfp4", 4, 32)]


def matrix(mode: str, bits: int, group: int, scale: float | None = None) -> QuantizedMatrix:
    w = mx.array(np.random.default_rng(14).normal(size=(16, 64)).astype(np.float32))
    packed, scales = mx.quantize(w, group_size=group, bits=bits, mode=mode)[:2]
    tensors = {"x.weight": packed, "x.scales": scales}
    if scale is not None:
        tensors["x.weight.global_scale"] = mx.array(scale)
    loaded = Weights(
        tensors,
        quantization={"mode": mode, "bits": bits, "group_size": group, "global_scale_convention": "multiplier"},
    ).matrix("x.weight", mx.bfloat16)
    assert isinstance(loaded, QuantizedMatrix)
    assert loaded.w is packed
    assert loaded.scales is scales
    return loaded


@pytest.mark.parametrize(("mode", "bits", "group"), FORMATS)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_format_matches_stock_mlx_and_preserves_encoded_scales(
    mode: str, bits: int, group: int, dtype: mx.Dtype
) -> None:
    q = matrix(mode, bits, group).astype(dtype)
    x = mx.array(np.random.default_rng(3).normal(size=(7, 64)).astype(np.float32)).astype(dtype)
    expected = mx.quantized_matmul(x, q.w, q.scales, mode=mode, bits=bits, group_size=group)
    assert_mlx_equal(mm(x, q), expected)
    assert q.scales.dtype == mx.uint8
    dequantized = mx.dequantize(q.w, q.scales, mode=mode, bits=bits, group_size=group, dtype=dtype)
    assert_mlx_equal(q.dense(), dequantized)
    ids = mx.array([[3, 1], [1, 5]])
    assert_mlx_equal(rows(q, ids), dequantized[ids])


@pytest.mark.parametrize("device", [mx.cpu, pytest.param(mx.gpu, marks=pytest.mark.metal)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("scale_kind", ["multiplier", "amax", "per-row"])
def test_nvfp4_unscaled_overflow_and_rounding_do_not_change_finite_products(
    device: mx.Device, dtype: mx.Dtype, scale_kind: str
) -> None:
    """Each encoded weight is 6 * 448, scaled down to a practical magnitude. The old fp16 intermediate overflows;
    bf16 rounds too soon. NumPy's float64 sum of the known weight values supplies the independent answer."""
    with mx.stream(device):
        q = QuantizedMatrix(
            mx.full((2, 8), 0x77777777, dtype=mx.uint32),  # E2M1 code 7 is 6
            mx.full((2, 4), 0x7E, dtype=mx.uint8),  # E4M3 code 0x7e is 448
            None,
            4,
            16,
            mode="nvfp4",
            global_scale=mx.array(0.0001),
            compute_dtype=dtype,
        )
        if scale_kind == "amax":
            q = replace(
                q, global_scale=mx.array(float(np.float32(0.0001) * np.float32(2688))), global_scale_is_amax=True
            )
        elif scale_kind == "per-row":
            q = replace(q, global_scale=None, row_multiplier=mx.array([0.0001, 0.0002]))
        x = mx.array(np.random.default_rng(4).uniform(0.5, 1.5, (1, 7, 64)).astype(np.float32)).astype(dtype)
        product = np.array(x.astype(mx.float32)).astype(np.float64).sum(-1, keepdims=True) * 2688
        scale = q.multiplier()
        assert scale is not None
        multiplier = np.array(scale).astype(np.float64)
        expected = mx.array(np.broadcast_to(product * multiplier, (1, 7, 2)).astype(np.float32)).astype(dtype)
        raw = mx.quantized_matmul(x, q.w, q.scales, mode="nvfp4")
        early = (raw.astype(mx.float32) * scale).astype(dtype)
        got = mm(x, q)
        assert got.dtype == dtype
        assert bool(mx.all(mx.isfinite(got)))
        assert_mlx_equal(got, expected)
        if dtype == mx.float16:
            assert not bool(mx.all(mx.isfinite(raw)))
        else:
            assert not bool(mx.array_equal(early, expected))


@pytest.mark.metal
def test_nvfp4_expert_global_scales_match_the_native_metal_operator() -> None:
    with mx.stream(mx.gpu):
        a = matrix("nvfp4", 4, 16, 0.013)
        bank = Stacked.of([a, replace(a, global_scale=mx.array(0.072))])
        x, ids = mx.ones((4, 1, 64), mx.bfloat16), mx.array([1, 0, 1, 0])
        assert bank.global_scale is not None
        assert bank.scales is not None
        expected = mx.gather_qmm(
            x, bank.w, bank.scales, rhs_indices=ids, mode="nvfp4", global_scale=bank.global_scale * 2688
        )
        assert_mlx_equal(bank.gather(x, ids), expected)


def test_nvfp4_expert_global_scales_on_the_cpu_scale_each_experts_output() -> None:
    """MLX's gather_qmm takes no global scale on the CPU: each pair's output is scaled by its own expert's, which may
    be a checkpoint multiplier or MLX's amax, mixed in one bank."""
    a = matrix("nvfp4", 4, 16, 0.013)
    b = replace(a, global_scale=mx.array(0.072 * 2688), global_scale_is_amax=True)
    mixed = Stacked.of([a, b])
    assert mixed.global_scale_is_amax
    x, ids = mx.ones((2, 1, 64), mx.bfloat16), mx.array([0, 1])
    expected = mx.stack([mm(x[0], a), mm(x[1], b)])
    assert_mlx_equal(mixed.gather(x, ids), expected)


def test_nvfp4_cpu_experts_scale_before_an_unscaled_fp16_product_overflows() -> None:
    q = QuantizedMatrix(
        mx.full((2, 8), 0x77777777, dtype=mx.uint32),
        mx.full((2, 4), 0x7E, dtype=mx.uint8),
        None,
        4,
        16,
        mode="nvfp4",
        global_scale=mx.array(0.0001),
        compute_dtype=mx.float16,
    )
    bank = Stacked.of([q, replace(q, global_scale=mx.array(0.0002))])
    x, ids = mx.ones((3, 1, 64), mx.float16), mx.array([1, 0, 1])
    expected = mx.array([64 * 6 * 448 * scale for scale in (0.0002, 0.0001, 0.0002)]).astype(mx.float16)
    expected = mx.broadcast_to(expected[:, None, None], (3, 1, 2))
    got = bank.gather(x, ids)
    assert_mlx_equal(got, expected)


@pytest.mark.metal
def test_native_mlx_expert_scales_are_amax_not_checkpoint_multipliers() -> None:
    from ippon.quantization import inspect
    from ippon.safetensors import Tensor

    with mx.stream(mx.gpu):
        raw = mx.array(np.random.default_rng(5).normal(size=(2, 16, 64)).astype(np.float32))
        amax = mx.max(mx.abs(raw), axis=(-2, -1))
        pairs = [mx.quantize(raw[i], mode="nvfp4", global_scale=amax[i]) for i in range(2)]
        packed, scales = mx.stack([p[0] for p in pairs]), mx.stack([p[1] for p in pairs])
        config = {"mode": "nvfp4", "experts": {"global_scale": True}}
        headers = [
            Tensor("experts.weight", "U32", packed.shape),
            Tensor("experts.scales", "U8", scales.shape),
            Tensor("experts.global_scale", "F32", amax.shape),
        ]
        assert inspect(headers, config) == {"nvfp4": 1}
        q = Weights(
            {"experts.weight": packed, "experts.scales": scales, "experts.global_scale": amax},
            quantization=config,
        ).matrix("experts.weight", mx.bfloat16)
        assert isinstance(q, QuantizedMatrix)
        assert q.global_scale_is_amax
        assert q.w is packed
        assert q.scales is scales
        bank = Stacked.stored(q)
        x, ids = mx.ones((4, 1, 64), mx.bfloat16), mx.array([1, 0, 1, 0])
        expected = mx.gather_qmm(x, packed, scales, rhs_indices=ids, mode="nvfp4", global_scale=amax)
        assert_mlx_equal(bank.gather(x, ids), expected)
        with pytest.raises(UnsupportedModel, match="requires a scale tensor"):
            inspect(headers[:-1], config)
        without_flag = Weights(
            {"experts.weight": packed, "experts.scales": scales, "experts.global_scale": amax},
            quantization={"mode": "nvfp4"},
        ).matrix("experts.weight", mx.bfloat16)
        assert isinstance(without_flag, QuantizedMatrix)
        assert without_flag.global_scale_is_amax


def test_unsupported_encoding_mixture_within_one_bank_is_a_model_error() -> None:
    with pytest.raises(UnsupportedModel, match="one encoding"):
        Stacked.of([matrix("mxfp8", 8, 32), matrix("nvfp4", 4, 16)])


def test_mixed_projections_remain_packed_and_scales_stay_separate() -> None:
    a, b = matrix("mxfp8", 8, 32), matrix("nvfp4", 4, 16, 0.0123)
    dense = mx.ones((3, 64), mx.bfloat16)
    joined = concat([a, b, dense])
    assert isinstance(joined, JoinedMatrix)
    x = mx.ones((2, 64), mx.bfloat16)
    expected = mx.concatenate([mm(x, a), mm(x, b), x @ dense.T], axis=-1)
    assert_mlx_equal(mm(x, joined), expected)
    assert a.w in arrays([joined])


def test_one_format_joins_across_global_scales_with_a_multiplier_per_row() -> None:
    """Ollama's NVFP4 builds give each projection its own global scale: joined, they stay one packed matrix whose
    rows each keep their part's multiplier and values. All rows of a scaled product accumulate in fp32, including
    those whose multiplier is implicitly one."""
    b, plain = matrix("nvfp4", 4, 16, 0.0123), matrix("nvfp4", 4, 16)
    parts = (b, replace(b, global_scale=mx.array(2.0)), plain)
    joined = concat(parts)
    assert isinstance(joined, QuantizedMatrix)
    x = mx.array(np.random.default_rng(3).normal(size=(5, 64)).astype(np.float32)).astype(mx.bfloat16)
    dense = np.concatenate([np.array(p.dense(mx.float32)) for p in parts]).astype(np.float64)
    product = np.array(x.astype(mx.float32)).astype(np.float64) @ dense.T
    expected = mx.array(product.astype(np.float32)).astype(x.dtype)
    assert_mlx_equal(mm(x, joined), expected)
    np.testing.assert_array_equal(
        np.array(joined.dense(mx.float32)), np.concatenate([np.array(p.dense(mx.float32)) for p in parts])
    )
    again = concat([joined, plain])
    assert isinstance(again, QuantizedMatrix)
    np.testing.assert_array_equal(
        np.array(again.dense(mx.float32)),
        np.concatenate([np.array(p.dense(mx.float32)) for p in (*parts, plain)]),
    )
    with pytest.raises(TypeError, match="not embedding tables"):
        rows(joined, mx.array([0]))


def test_affine_projections_fuse_by_their_scales_and_different_bits_stay_packed() -> None:
    """Affine projections of one bits, group size and scale dtype fuse into one matrix, whatever their compute dtype
    field; a mixed-bit MLX build's fused q/k/v or gate/up stays its packed parts (it was dequantized to one
    full-precision matrix before)."""
    q, s, b = mx.quantize(mx.ones((8, 64), mx.float16), bits=8)
    first = QuantizedMatrix(q, s, b, 8, 64)
    assert isinstance(concat([first, first.astype(mx.float16)]), QuantizedMatrix)
    w = mx.array(np.random.default_rng(4).normal(size=(16, 64)).astype(np.float32))
    four, eight = (QuantizedMatrix(*mx.quantize(w, bits=bits), bits, 64) for bits in (4, 8))
    joined = concat([four, eight])
    assert isinstance(joined, JoinedMatrix)
    x = mx.ones((2, 64))
    expected = mx.concatenate([mm(x, four), mm(x, eight)], axis=-1)
    np.testing.assert_array_equal(np.array(mm(x, joined)), np.array(expected))


@pytest.mark.parametrize(("mode", "bits", "group"), FORMATS)
def test_same_format_fuses_and_expert_banks_keep_the_mode(mode: str, bits: int, group: int) -> None:
    a = matrix(mode, bits, group)
    joined = concat([a, a])
    assert isinstance(joined, QuantizedMatrix)
    assert_mlx_equal(joined.dense(), mx.concatenate([a.dense(), a.dense()]))
    x = mx.ones((3, 1, 64), mx.bfloat16)
    bank = Stacked.of([a, a]).astype(mx.bfloat16)
    ids = mx.array([1, 0, 1])
    assert bank.scales is not None
    expected = mx.gather_qmm(x, bank.w, bank.scales, rhs_indices=ids, mode=mode)
    assert_mlx_equal(bank.gather(x, ids), expected)
    other = Stacked.of([matrix("nvfp4", 4, 16, 0.01)] * 2)
    mixed = Stacked.join([bank, other])
    assert isinstance(mixed, JoinedStacked)
    assert_mlx_equal(mixed.gather(x, ids), mx.concatenate([bank.gather(x, ids), other.gather(x, ids)], axis=-1))


@pytest.mark.parametrize("fault", ["mode", "group", "bits", "biases", "scales", "global", "missing"])
def test_bad_format_metadata_is_rejected_before_matrix_execution(fault: str) -> None:
    q = matrix("mxfp8", 8, 32)
    tensors = {"x.weight": q.w, "x.scales": q.scales}
    config: dict[str, Any] = {"mode": "mxfp8", "bits": 8, "group_size": 32}
    if fault == "mode":
        config["mode"] = "unknown"
    elif fault == "group":
        config["group_size"] = 64
    elif fault == "bits":
        config["bits"] = 4
    elif fault == "biases":
        tensors["x.biases"] = mx.ones(q.scales.shape)
    elif fault == "scales":
        tensors["x.scales"] = q.scales.astype(mx.float16)
    elif fault == "global":
        tensors["x.global_scale"] = mx.array(2.0)
    else:
        del tensors["x.scales"]
    with pytest.raises(UnsupportedModel):
        Weights(tensors, quantization=config).matrix("x.weight")


def test_per_layer_metadata_overrides_the_global_format_and_dense_layers_stay_dense() -> None:
    """A layer's own entry overrides the global format, `false` keeps it dense and `true` reads the global one."""
    a, b = matrix("mxfp8", 8, 32), matrix("nvfp4", 4, 16)
    tensors = {
        "a.weight": a.w,
        "a.scales": a.scales,
        "b.weight": b.w,
        "b.scales": b.scales,
        "c.weight": mx.ones((4, 64), mx.bfloat16),
        "d.weight": a.w,
        "d.scales": a.scales,
    }
    w = Weights(
        tensors,
        quantization={
            "mode": "mxfp8",
            "bits": 8,
            "group_size": 32,
            "b": {"mode": "nvfp4", "bits": 4, "group_size": 16},
            "c": False,
            "d": True,
        },
    )
    assert isinstance(w.matrix("a.weight"), QuantizedMatrix)
    second = w.matrix("b.weight")
    assert isinstance(second, QuantizedMatrix)
    assert second.mode == "nvfp4"
    assert w.matrix("c.weight").dtype == mx.bfloat16
    fourth = w.matrix("d.weight")
    assert isinstance(fourth, QuantizedMatrix)
    assert fourth.mode == "mxfp8"


def test_foreign_byte_packing_cannot_be_mistaken_for_dense_weights() -> None:
    from ippon.quantization import inspect
    from ippon.safetensors import Tensor

    with pytest.raises(UnsupportedModel, match="unsupported packed layout"):
        Weights({"x.weight": mx.ones((8, 64), mx.uint8)}).matrix("x.weight", mx.bfloat16)
    with pytest.raises(UnsupportedModel, match="unsupported packed layout"):
        inspect([Tensor("x.weight", "U8", (8, 64))], None)


@pytest.mark.metal
@pytest.mark.parametrize(("mode", "bits", "group"), FORMATS)
@pytest.mark.parametrize("length", [128, 4096])
def test_real_metal_at_decision_input_lengths(mode: str, bits: int, group: int, length: int) -> None:
    with mx.stream(mx.gpu):
        q = matrix(mode, bits, group, 0.013 if mode == "nvfp4" else None)
        x = mx.ones((length, 64), mx.bfloat16)
        expected = mx.quantized_matmul(
            x.astype(mx.float32) if q.global_scale is not None else x, q.w, q.scales, mode=mode
        )
        if q.global_scale is not None:
            expected = (expected.astype(mx.float32) * q.global_scale).astype(mx.bfloat16)
        assert_mlx_equal(mm(x, q), expected)


def write_safetensors(path: Path, stored: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header, offset = {}, 0
    for name, (dtype, shape, data) in stored.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    blob = b"".join(data for _, _, data in stored.values())
    path.write_bytes(struct.pack("<Q", len(text)) + text + blob)


def test_a_modelopt_export_reads_as_mlx_packings_at_its_own_values(tmp_path: Path) -> None:
    """NVIDIA ModelOpt's NVFP4 (codes two to a byte, e4m3 scales per 16, weight_scale_2) and FP8 (e4m3, one fp32 scale)
    load packed, at the values the format defines, and an FP8 product whose unscaled sum passes fp16's range stays
    finite."""
    codes = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]) + bytes([0x77] * 8)  # codes 0..15, then all 6.0
    stored = {
        "a.weight": ("U8", (2, 8), codes),
        "a.weight_scale": ("F8_E4M3", (2, 1), bytes([0x38, 0x40])),  # 1.0, 2.0
        "a.weight_scale_2": ("F32", (), struct.pack("<f", 0.5)),
        "a.input_scale": ("F32", (), struct.pack("<f", 3.0)),
        "b.weight": ("F8_E4M3", (2, 32), bytes([0x7E] * 32) + bytes([0x38, 0xB8] * 16)),  # 448; 1.0, -1.0
        "b.weight_scale": ("F32", (), struct.pack("<f", 2.0**-8)),
    }
    write_safetensors(tmp_path / "model.safetensors", stored)
    layers = {"a": {"quant_algo": "NVFP4", "group_size": 16}, "b": {"quant_algo": "FP8"}}
    quantization = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": quantization}))

    model = ModelDir.open(tmp_path)
    assert model.source.formats(model, model.source.stored(model)) == {"nvfp4": 1, "mxfp8": 1}
    weights = model.source.weights(model, None, ())
    assert "a.input_scale" not in weights
    half = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 0, -0.25, -0.5, -0.75, -1, -1.5, -2, -3]
    a, b = weights.matrix("a.weight", mx.float16), weights.matrix("b.weight", mx.float16)
    assert isinstance(a, QuantizedMatrix)
    assert isinstance(b, QuantizedMatrix)
    assert np.array(a.dense(mx.float32)).tolist() == [half, [6.0] * 16]
    assert np.array(b.dense(mx.float32)).tolist() == [[1.75] * 32, [2.0**-8, -(2.0**-8)] * 16]
    product = mm(mx.full((1, 32), 8.0, mx.float16), b)  # unscaled, row 0 sums 32 x 448 x 8 = 114,688
    assert np.array(product.astype(mx.float32)).tolist() == [[448.0, 0.0]]


def test_compressed_tensors_fp8_and_int4_builds_read_as_mlx_packings(tmp_path: Path) -> None:
    """A compressed-tensors FP8 build (e4m3, one bf16 scale per row: vllm-sr's MOBIUS-1 Flash FP8) loads packed at the
    values the format defines; q and k join as one matrix whose product is that of the values; another scheme is
    refused. Its INT4 build (int32 words of eight 4-bit steps, a bf16 scale per 32, a weight being (step - 8) x scale)
    loads as MLX's affine 4-bit at those values, a negative scale (GPTQ searches signed ones) included, and so does
    one with zero points (eight rows' to an int32 word: vllm-sr's d3.1-nano INT4), a weight being (step - zero) x
    scale."""
    bf16 = {0.5: b"\x00\x3f", 0.25: b"\x80\x3e", 2.0: b"\x00\x40", -0.25: b"\x80\xbe"}
    stored = {
        "q.weight": ("F8_E4M3", (2, 32), bytes([0x38] * 32) + bytes([0x40, 0xB8] * 16)),  # 1.0; 2.0, -1.0
        "q.weight_scale": ("BF16", (2, 1), bf16[0.5] + bf16[0.25]),
        "k.weight": ("F8_E4M3", (2, 32), bytes([0x7E] * 32) + bytes([0x30] * 32)),  # 448; 0.5
        "k.weight_scale": ("BF16", (2, 1), bf16[2.0] + bf16[0.5]),
        "norm.weight": ("BF16", (2,), bf16[0.5] * 2),
    }
    write_safetensors(tmp_path / "model.safetensors", stored)
    fp8 = {"num_bits": 8, "type": "float", "symmetric": True, "group_size": None}
    per_row: dict[str, object] = {**fp8, "strategy": "channel", "dynamic": False}
    scheme = {
        "targets": ["re:.*(q|k)$"],
        "weights": per_row,
        "input_activations": {**fp8, "strategy": "token", "dynamic": True},
        "output_activations": None,
    }
    quantization = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {"group_0": scheme},
        "kv_cache_scheme": None,
    }
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": quantization}))

    model = ModelDir.open(tmp_path)
    assert model.source.formats(model, model.source.stored(model)) == {"mxfp8": 2}
    weights = model.source.weights(model, None, ())
    q, k = weights.matrix("q.weight", mx.bfloat16), weights.matrix("k.weight", mx.bfloat16)
    assert isinstance(q, QuantizedMatrix)
    assert isinstance(k, QuantizedMatrix)
    assert np.array(q.dense(mx.float32)).tolist() == [[0.5] * 32, [0.5, -0.25] * 16]
    assert np.array(k.dense(mx.float32)).tolist() == [[896.0] * 32, [0.25] * 32]
    joined = concat([q, k])
    x = mx.array(np.random.default_rng(5).normal(size=(3, 32)).astype(np.float32)).astype(mx.bfloat16)
    dense = np.concatenate([np.array(m.dense(mx.float32)) for m in (q, k)]).astype(np.float64)
    expected = np.array(x.astype(mx.float32)).astype(np.float64) @ dense.T
    assert_mlx_equal(mm(x, joined), mx.array(expected.astype(np.float32)).astype(mx.bfloat16))
    grouped = {**scheme, "weights": {**per_row, "strategy": "group", "group_size": 128}}
    with pytest.raises(UnsupportedModel, match="one scale per row"):
        modelopt.quantization({**quantization, "config_groups": {"group_0": grouped}})

    int4 = tmp_path / "int4"
    int4.mkdir()
    words = struct.pack("<8I", *[0x99999999] * 4, *[0xF0F0F0F0] * 4)  # steps 9; then 0, 15, the first in the low bits
    stored4 = {
        "q.weight_packed": ("I32", (2, 4), words),
        "q.weight_scale": ("BF16", (2, 1), bf16[0.5] + bf16[-0.25]),
        "q.weight_shape": ("I64", (2,), struct.pack("<2q", 2, 32)),
        "norm.weight": ("BF16", (2,), bf16[0.5] * 2),
    }
    write_safetensors(int4 / "model.safetensors", stored4)
    groups = {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 32, "dynamic": False}
    scheme4 = {**scheme, "weights": groups, "input_activations": None}
    packed = {**quantization, "format": "pack-quantized", "config_groups": {"group_0": scheme4}}
    (int4 / "config.json").write_text(json.dumps({"quantization_config": packed}))
    model = ModelDir.open(int4)
    assert model.source.formats(model, model.source.stored(model)) == {"affine": 1}
    q4 = model.source.weights(model, None, ()).matrix("q.weight", mx.bfloat16)
    assert isinstance(q4, QuantizedMatrix)
    assert np.array(q4.dense(mx.float32)).tolist() == [[0.5] * 32, [2.0, -1.75] * 16]
    zeroed = tmp_path / "int4-zeros"
    zeroed.mkdir()
    zeros = ("I32", (1, 1), struct.pack("<I", 0xF3))  # row 0's zero 3, row 1's 15
    write_safetensors(zeroed / "model.safetensors", {**stored4, "q.weight_zero_point": zeros})
    asymmetric = {**scheme4, "weights": {**groups, "symmetric": False}}
    config = {"quantization_config": {**packed, "config_groups": {"group_0": asymmetric}}}
    (zeroed / "config.json").write_text(json.dumps(config))
    model = ModelDir.open(zeroed)
    q4 = model.source.weights(model, None, ()).matrix("q.weight", mx.bfloat16)
    assert isinstance(q4, QuantizedMatrix)
    assert np.array(q4.dense(mx.float32)).tolist() == [[3.0] * 32, [3.75, 0.0] * 16]
    reordered = {**scheme4, "weights": {**groups, "actorder": "group"}}
    with pytest.raises(UnsupportedModel, match="INT4 in groups"):
        modelopt.quantization({**packed, "config_groups": {"group_0": reordered}})


def test_a_modelopt_export_passes_the_check_and_loads_only_as_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ippon pull nemotron:nvfp4` checks a ModelOpt export from its headers before any download: its e4m3 and
    two-codes-a-byte matrices are checked as the MLX packings they load as, not refused as unknown layouts. Its
    matrices are quantized already, so a precision that quantizes them again is refused, not reported as loaded, nor
    offered on a Mac too small for it."""
    stored = {
        "classifier.weight": ("U8", (2, 8), bytes(16)),
        "classifier.weight_scale": ("F8_E4M3", (2, 1), bytes([0x38, 0x40])),
        "classifier.weight_scale_2": ("F32", (), struct.pack("<f", 0.5)),
        "classifier.input_scale": ("F32", (), struct.pack("<f", 3.0)),
    }
    write_safetensors(tmp_path / "model.safetensors", stored)
    layers = {"classifier": {"quant_algo": "NVFP4", "group_size": 16}}
    quantization = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
    config = {
        "model_type": "bert",
        "architectures": ["BertForSequenceClassification"],
        "id2label": {"0": "no", "1": "yes"},
    }
    (tmp_path / "config.json").write_text(json.dumps({**config, "quantization_config": quantization}))
    (tmp_path / "tokenizer.json").write_text("{}")

    found = locate.inspect(str(tmp_path), metadata_only=True)
    assert quantization_formats(found.stored, found.directory.quantization) == {"nvfp4": 1}
    narrow = [  # 24 columns: one and a half groups of 16, which no scale shape stores
        Tensor(name, dtype, (2, 12) if name == "classifier.weight" else shape)
        for name, (dtype, shape, _) in stored.items()
    ]
    with pytest.raises(UnsupportedModel, match="NVFP4 needs a width in 16s"):
        modelopt.plan(narrow, modelopt.quantization(quantization))
    assert found.as_stored
    with pytest.raises(UnsupportedModel, match="quantized already"):
        Decider.load(str(tmp_path), precision="q8", warm_up=False)
    monkeypatch.setattr(admission, "budget", lambda working_set: 0)
    with pytest.raises(InsufficientMemory, match=r"No precision fits\. Choose a smaller published build"):
        Decider.load(str(tmp_path), warm_up=False)
