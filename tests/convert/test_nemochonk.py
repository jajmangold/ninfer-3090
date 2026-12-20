"""NemoChonk converter part 1 (config + dense): emitted config contract, byte-exact direct
tensors, dropped-qscale accounting, and the allowlist refusals. MoE expert banks are slice
S3 and must refuse here, not convert."""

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
    assert set(dropped) == qscales and len(dropped) == len(qscales) == 13
    emitted = {_source_name(p) for p in model.parameters.values()}
    assert emitted.isdisjoint(qscales)
    assert emitted == set(expected) - qscales
    assert source_names == emitted | qscales
    objects = {name: (obj, digest) for name, obj, digest in _objects(tmp_path / "tiny.ninfer")}
    assert set(objects) == set(model.parameters)
    for name, parameter in model.parameters.items():
        obj, digest = objects[name]
        assert digest == _sha(_tensor_bytes(expected[_source_name(parameter)])), name
        assert obj.format == parameter.direct_format, name
        assert obj.shape == parameter.shape, name
    assert report["formats"] == {"bf16": len(objects) - 2, "fp32": 2}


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


def test_expert_bank_tensors_refused_until_s3(tmp_path):
    path = fixture.write(tmp_path / "tiny", include_experts=True)
    with SafetensorsSource(path) as store, pytest.raises(NemochonkError, match="S3"):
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
    assert report["formats"] == {"bf16": len(fixture.tensors()) - 15, "fp32": 2}
