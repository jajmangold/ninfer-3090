"""NemoChonk converter: native nested params.json reading (#79 S6).

The real checkpoint ships the nested Mistral ``params.json`` schema beside the weights,
not a flat ``config.json``. The converter must discover ``params.json`` when no
``config.json`` exists, flatten the nested leaves by dotted path (S4 census mapping),
and emit exactly the flat path's 24-key contract — including refusals that name the
nested leaf, never a flat key. The flat path itself is pinned unchanged by the whole
of ``test_nemochonk.py`` (run together in the gate); nothing flat is duplicated here.

Host-only, synthetic toy tensors; no real checkpoint data, no GPU.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from tools.artifact.reader import Artifact
from tools.convert.nemochonk import NemochonkError, build_model, text_config
from tools.convert.sources.safetensors import SafetensorsSource

from . import nemochonk_fixture as fixture

ROOT = Path(__file__).resolve().parents[2]


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _expected_contract() -> dict:
    """The 24-key emitted contract (same literal as test_nemochonk.py's contract test)."""
    return {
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


def test_nested_params_emit_the_flat_contract():
    nested = text_config(fixture.nested_source_config())
    assert nested == text_config(fixture.source_config())
    assert nested == _expected_contract()
    # Alias trap: top-level norm_eps (1e-5), never dsa.norm_eps (1e-6) or mtp.dsa's.
    assert nested["rms_norm_eps"] == _f32(fixture.EPS)
    # Trap B: hidden_size reads `dim`, dense_hidden reads `hidden_dim` (distinct here).
    assert nested["hidden_size"] == fixture.HIDDEN
    assert nested["dense_hidden"] == fixture.DENSE_HIDDEN


def test_nested_params_only_checkpoint_builds(tmp_path):
    path = fixture.write(
        tmp_path / "tiny",
        config=fixture.nested_source_config(),
        config_name="params.json",
    )
    with SafetensorsSource(path) as store:
        nested_model = build_model(store)
    flat_path = fixture.write(tmp_path / "flat")
    with SafetensorsSource(flat_path) as store:
        flat_model = build_model(store)
    assert nested_model.config == flat_model.config
    assert set(nested_model.parameters) == set(flat_model.parameters)


def test_cli_converts_params_only_checkpoint(tmp_path):
    source = fixture.write(
        tmp_path / "tiny",
        config=fixture.nested_source_config(),
        config_name="params.json",
    )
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
    assert report["formats"] == {"bf16": len(fixture.tensors()) - 47, "fp32": 2, "mxfp4": 4}


def test_config_json_wins_over_params_json(tmp_path):
    path = fixture.write(tmp_path / "tiny")
    decoy = fixture.nested_source_config()
    decoy["dim"] = fixture.DENSE_HIDDEN  # if params won, hidden_size would be wrong
    (path / "params.json").write_text(json.dumps(decoy))
    with SafetensorsSource(path) as store:
        model = build_model(store)
    assert model.config["hidden_size"] == fixture.HIDDEN


def _mutated(mutate) -> dict:
    config = copy.deepcopy(fixture.nested_source_config())
    mutate(config)
    return config


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda c: c.pop("gdp"), r"gdp\.qk_head_dim: missing"),
        (lambda c: c["moe"].pop("routed_scale"), r"moe\.routed_scale: missing"),
        (
            lambda c: c["residual"]["wide_residual"].pop("num_residuals"),
            r"residual\.wide_residual\.num_residuals: missing",
        ),
        (lambda c: c["gdp"].__setitem__("n_v_heads", c["gdp"]["n_v_heads"] + 1), r"gdp heads"),
        (lambda c: c.__setitem__("hidden_size", fixture.HIDDEN), r"both flat.*nested"),
        (lambda c: c["residual"]["wide_residual"].__setitem__("num_residuals", 4), r"streams"),
        (lambda c: c.__setitem__("gdp", None), r"gdp\.qk_head_dim: missing"),
    ],
)
def test_nested_refusals_name_the_leaf(mutate, match):
    with pytest.raises(NemochonkError, match=match):
        text_config(_mutated(mutate))
