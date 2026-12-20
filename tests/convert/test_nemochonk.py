"""NemoChonk converter (config + dense + MoE banks): emitted config contract, byte-exact
direct tensors, dropped-qscale accounting, the allowlist refusals, and slice S3's bars —
artifact MXFP4 code/scale planes memcmp-equal to the concatenated checkpoint bytes in
expert order (100%, no tolerance), torch-side E2M1 decode identical on both sides."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.artifact.codecs.mxfp4 import decode_mxfp4_words
from tools.artifact.layouts import mxfp4_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorObject, binding_parts
from tools.convert.nemochonk import NemochonkError, build_model, nemochonk_direct
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

from . import nemochonk_fixture as fixture

ROOT = Path(__file__).resolve().parents[2]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    flat = tensor.contiguous().reshape(-1)
    if flat.dtype == torch.bfloat16:
        flat = flat.view(torch.int16)
    return flat.numpy().tobytes()


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _source_name(parameter) -> str:
    # tensor_source labels are "{store.path}:{name}[{begin}:{end})".
    return re.search(r":(.+)\[\d+:\d+\]$", parameter.source.label).group(1)


def _convert(source: SafetensorsSource, out: Path, dropped: list[str] | None = None):
    model = build_model(source, fixture.source_config(), dropped_qscales=dropped)
    recipe = Recipe(model)
    nemochonk_direct(model, recipe, {"base": source})
    return model, convert(model, recipe, out, device="cpu")


def _objects(out: Path):
    with Artifact(out) as artifact:
        names = {}
        for name, binding in artifact.directory.bindings.items():
            for object_id, _, _ in binding_parts(binding, artifact.by_id, name):
                names[object_id] = name
        for obj in artifact.directory.objects:
            if isinstance(obj, TensorObject):
                yield names[obj.id], obj, _sha(artifact.read_range(obj.offset, obj.bytes))


def _payloads(out: Path) -> dict[str, bytes]:
    with Artifact(out) as artifact:
        names = {}
        for name, binding in artifact.directory.bindings.items():
            for object_id, _, _ in binding_parts(binding, artifact.by_id, name):
                names[object_id] = name
        return {
            names[obj.id]: artifact.read_range(obj.offset, obj.bytes)
            for obj in artifact.directory.objects
            if isinstance(obj, TensorObject)
        }


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _decode_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Torch-side decode: E2M1 LUT (low nibble first) x 2^(scale_byte-127) per 32 K."""
    rows, half = packed.shape
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, half * 2)
    values = torch.tensor(_E2M1, dtype=torch.float32)[codes.long()]
    multipliers = torch.pow(2.0, scales.float() - 127.0).repeat_interleave(32, dim=1)
    return values * multipliers


def test_emitted_config_matches_the_contract(tmp_path):
    path = fixture.write(tmp_path / "tiny")
    with SafetensorsSource(path) as store:
        model = build_model(store, fixture.source_config())
        # Defaults to the checkpoint config.json beside the weights.
        assert build_model(store).config == model.config
    assert model.config == {
        "architecture": "nemochonk",
        "model_type": "nemochonk_text",
        "hidden_size": fixture.HIDDEN,
        "vocab_size": fixture.VOCAB,
        "rms_norm_eps": _f32(fixture.EPS),
        "streams": 3,
        "gdp_heads": fixture.GDP_HEADS,
        "gdp_dk": fixture.GDP_DK,
        "gdp_dv": fixture.GDP_DV,
        "gdp_conv_kernel": fixture.GDP_CONV,
        "gdp_householder": fixture.GDP_HOUSE,
        "mqa_q_heads": fixture.MQA_Q,
        "mqa_kv_heads": fixture.MQA_KV,
        "mqa_head_dim": fixture.MQA_DIM,
        "indexer_heads": fixture.IDX_HEADS,
        "indexer_dim": fixture.IDX_DIM,
        "indexer_topk": fixture.IDX_TOPK,
        "experts": fixture.EXPERTS,
        "experts_per_token": fixture.TOP_K,
        "moe_latent": fixture.LATENT,
        "ffn_hidden": fixture.FFN_HIDDEN,
        "dense_hidden": fixture.DENSE_HIDDEN,
        "routed_scale": _f32(fixture.ROUTED_SCALE),
        "hybrid_layer_pattern": fixture.PATTERN,
    }
    params = model.parameters
    # Globals.
    assert params["text/token_embedding"].shape == (fixture.VOCAB, fixture.HIDDEN)
    assert params["text/output_head"].shape == (fixture.VOCAB, fixture.HIDDEN)
    assert params["text/final_norm"].shape == (fixture.HIDDEN,)
    assert params["text/readout_logit"].shape == (3,)
    # GDP-only layer 3 has no FFN side; slot 1/5 are E slots and own no layer.
    assert "text/layers/3/gdp/query" in params
    assert "text/layers/3/mlp/w1" not in params and "text/layers/3/moe/router" not in params
    assert not any(name.startswith("text/layers/1/") for name in params)
    assert "text/layers/0/moe/router" in params and "text/layers/4/attention/query" in params
    assert "text/layers/2/mlp/w1" in params and "text/layers/6/mlp/w2" in params


def test_direct_tensors_are_byte_exact_and_qscales_counted(tmp_path):
    path = fixture.write(tmp_path / "tiny")
    dropped: list[str] = []
    with SafetensorsSource(path) as store:
        source_names = set(store.weight_map)
        model, report = _convert(store, tmp_path / "tiny.ninfer", dropped)
    expected = fixture.tensors()
    qscales = {name for name in expected if name.endswith("qscale_weight")}
    expert_tensors = {name for name in expected if ".experts." in name}
    assert set(dropped) == qscales and len(dropped) == len(qscales) == 13
    direct = {n: p for n, p in model.parameters.items() if p.source.read_encoded is None}
    emitted = {_source_name(p) for p in direct.values()}
    assert emitted.isdisjoint(qscales)
    assert emitted == set(expected) - qscales - expert_tensors
    assert source_names == emitted | qscales | expert_tensors
    objects = {name: (obj, digest) for name, obj, digest in _objects(tmp_path / "tiny.ninfer")}
    assert set(objects) == set(model.parameters)
    for name, parameter in model.parameters.items():
        obj, digest = objects[name]
        if parameter.source.read_encoded is not None:
            assert obj.format == "mxfp4", name
        else:
            assert digest == _sha(_tensor_bytes(expected[_source_name(parameter)])), name
            assert obj.format == parameter.direct_format, name
        assert obj.shape == parameter.shape, name
    assert report["formats"] == {"bf16": len(objects) - 6, "fp32": 2, "mxfp4": 4}


def test_router_biases_kept_fp32(tmp_path):
    path = fixture.write(tmp_path / "tiny")
    with SafetensorsSource(path) as store:
        model = build_model(store, fixture.source_config())
    for layer in (0, 4):
        parameter = model.parameters[f"text/layers/{layer}/moe/router_biases"]
        assert parameter.shape == (fixture.EXPERTS,) and parameter.direct_format == "fp32"


def test_unknown_tensor_refused(tmp_path):
    path = fixture.write(
        tmp_path / "tiny",
        extra={"bogus.weight": torch.zeros(4, dtype=torch.bfloat16)},
    )
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="unknown"):
        build_model(store, fixture.source_config())


def test_vision_and_mtp_tensors_refused_in_text_only_mode(tmp_path):
    path = fixture.write(
        tmp_path / "tiny",
        extra={
            "vision_encoder.layers.0.attn.q.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        },
    )
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="unknown"):
        build_model(store, fixture.source_config())


def test_missing_tensor_refused(tmp_path):
    path = fixture.write(tmp_path / "tiny", drop=("layers.0.attention.wq.weight",))
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="missing"):
        build_model(store, fixture.source_config())


def test_wrong_shape_refused(tmp_path):
    path = fixture.write(
        tmp_path / "tiny",
        replace={"layers.4.attention.wo.weight": torch.zeros(8, 8, dtype=torch.bfloat16)},
    )
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="attention\\.wo"):
        build_model(store, fixture.source_config())


def test_fixture_expert_bytes_are_hand_packed_mxfp4():
    # Pin the fixture itself: the S3 bars below are only as strong as these bytes.
    tensors = fixture.tensors()
    packed = torch.cat(
        [t.reshape(-1) for name, t in sorted(tensors.items()) if ".experts." in name and name.endswith(".weight")]
    )
    nibbles = torch.cat((packed & 15, packed >> 4))
    assert set(nibbles.tolist()) == set(range(16))  # both nibbles, +/-6, -0.0, negatives
    assert {7, 15, 8} <= set(nibbles.tolist())
    scales = {
        int(b)
        for name, t in tensors.items()
        if ".experts." in name and name.endswith("weight_scale")
        for b in t.reshape(-1).tolist()
    }
    assert scales == set(fixture.MXFP4_SCALE_BYTES)
    zero_block = tensors["layers.0.experts.1.w1.weight"][1]
    assert not zero_block.any()
    assert (zero_block == 0).all() and tensors["layers.0.experts.1.w1.weight_scale"][1, 0] != 0


def test_moe_banks_bit_exact_and_decode_identical(tmp_path):
    path = fixture.write(tmp_path / "tiny")
    with SafetensorsSource(path) as store:
        model, _report = _convert(store, tmp_path / "tiny.ninfer")
    expected = fixture.tensors()
    payloads = _payloads(tmp_path / "tiny.ninfer")
    banks = {
        "w1": (fixture.EXPERTS * fixture.FFN_HIDDEN, fixture.LATENT),
        "w2": (fixture.EXPERTS * fixture.LATENT, fixture.FFN_HIDDEN),
    }
    for layer in (0, 4):
        for part, shape in banks.items():
            name = f"text/layers/{layer}/moe/experts/{part}"
            parameter = model.parameters[name]
            assert parameter.shape == shape, name
            assert parameter.source.read_encoded(0, 1).format == "mxfp4", name
            exp_codes = b"".join(
                expected[f"layers.{layer}.experts.{e}.{part}.weight"].numpy().tobytes()
                for e in range(fixture.EXPERTS)
            )
            exp_scales = b"".join(
                expected[f"layers.{layer}.experts.{e}.{part}.weight_scale"].numpy().tobytes()
                for e in range(fixture.EXPERTS)
            )
            payload = payloads[name]
            geometry = mxfp4_geometry("mxfp4", shape)
            # Bar 1 (100%, no tolerance): planes memcmp-equal to concatenated checkpoint bytes.
            assert payload[: geometry.code_plane_bytes] == exp_codes, name
            assert (
                payload[
                    geometry.scale_plane_offset : geometry.scale_plane_offset
                    + geometry.scale_plane_bytes
                ]
                == exp_scales
            ), name
            assert payload[geometry.code_plane_bytes : geometry.scale_plane_offset] == bytes(
                geometry.scale_plane_offset - geometry.code_plane_bytes
            ), name
            codes, scales = decode_mxfp4_words(payload, shape)
            assert codes.numpy().tobytes() == exp_codes, name
            assert scales.numpy().tobytes() == exp_scales, name
            # Bar 2: torch-side decode identical on both sides.
            ckpt_codes = torch.cat(
                [expected[f"layers.{layer}.experts.{e}.{part}.weight"] for e in range(fixture.EXPERTS)]
            )
            ckpt_scales = torch.cat(
                [expected[f"layers.{layer}.experts.{e}.{part}.weight_scale"] for e in range(fixture.EXPERTS)]
            )
            assert torch.equal(_decode_mxfp4(ckpt_codes, ckpt_scales), _decode_mxfp4(codes, scales)), name


def test_missing_expert_tensor_refused(tmp_path):
    path = fixture.write(tmp_path / "tiny", drop=("layers.0.experts.2.w1.weight",))
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="missing"):
        build_model(store, fixture.source_config())


def test_wrong_expert_scale_shape_refused(tmp_path):
    path = fixture.write(
        tmp_path / "tiny",
        replace={
            "layers.4.experts.1.w2.weight_scale": torch.zeros(
                (fixture.LATENT, fixture.FFN_HIDDEN // 32 + 1), dtype=torch.uint8
            )
        },
    )
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match=r"w2\.weight_scale"):
        build_model(store, fixture.source_config())


def test_wrong_expert_dtype_refused(tmp_path):
    path = fixture.write(
        tmp_path / "tiny",
        replace={"layers.0.experts.0.w1.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
    )
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match=r"experts\.0\.w1\.weight"):
        build_model(store, fixture.source_config())


def test_expert_count_mismatch_refused(tmp_path):
    base = fixture.tensors()
    extra = {
        f"layers.0.experts.{fixture.EXPERTS}.{part}.{suffix}": base[
            f"layers.0.experts.0.{part}.{suffix}"
        ].clone()
        for part in ("w1", "w2")
        for suffix in ("weight", "weight_scale")
    }
    path = fixture.write(tmp_path / "tiny", extra=extra)
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="expert count"):
        build_model(store, fixture.source_config())


def test_bad_source_config_refused(tmp_path):
    path = fixture.write(tmp_path / "tiny")
    with SafetensorsSource(path) as store:
        bad_pattern = {**fixture.source_config(), "hybrid_layer_pattern": "MZ"}
        with pytest.raises(NemochonkError, match="hybrid_layer_pattern"):
            build_model(store, bad_pattern)
        bad_streams = {**fixture.source_config(), "streams": 4}
        with pytest.raises(NemochonkError, match="streams"):
            build_model(store, bad_streams)


def test_cli_converts_a_nemochonk_checkpoint(tmp_path):
    source = fixture.write(tmp_path / "tiny")
    out = tmp_path / "tiny.ninfer"
    result = subprocess.run(
        [
            sys.executable, "-B", "-m", "tools.convert",
            "--model", str(source),
            "--recipe", "nemochonk_direct",
            "--out", str(out),
            "--device", "cpu",
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with Artifact(out) as artifact:
        config = artifact.directory.components["text"]["config"]
    assert config["architecture"] == "nemochonk"
    assert config["model_type"] == "nemochonk_text"
    assert config["hybrid_layer_pattern"] == fixture.PATTERN
    report = json.loads(Path(str(out) + ".conversion.json").read_text())
    # 13 dropped qscales + 32 expert tensors folded into 4 mxfp4 banks + 2 fp32 router biases.
    assert report["formats"] == {"bf16": len(fixture.tensors()) - 47, "fp32": 2, "mxfp4": 4}
