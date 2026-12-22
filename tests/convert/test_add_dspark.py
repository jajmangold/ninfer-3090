"""Check fixed-width MiniCPM5 DSpark conversion and quantized GGUF inputs."""

import struct

import pytest
import torch

from tools.artifact.schema import ArtifactError
from tools.convert.add_dspark import _chunks, _config
from tools.convert.sources.gguf import GgufModel, tensor_source

from .gguf_writer import write_gguf


def test_draft_taps_are_layer_inputs_and_not_outputs():
    target = {
        "model_type": "minicpm5_text",
        "hidden_size": 2048,
        "vocab_size": 130560,
        "num_hidden_layers": 28,
    }
    metadata = {
        "general.architecture": "dflash",
        "dflash.block_count": 5,
        "dflash.block_size": 7,
        "dflash.embedding_length": 2048,
        "dflash.feed_forward_length": 8192,
        "dflash.attention.head_count": 32,
        "dflash.attention.head_count_kv": 2,
        "dflash.attention.key_length": 128,
        "dflash.attention.value_length": 128,
        "dflash.sample_from_anchor": True,
        "dflash.target_layers": [2, 8, 14, 20, 26],
        "dflash.rope.freq_base": 5000000.0,
        "tokenizer.ggml.mask_token_id": 5,
        "dflash.context_length": 524288,
        "dflash.attention.layer_norm_rms_epsilon": 1.0e-6,
    }
    config = _config(target, metadata, False)["dflash_config"]
    assert config["target_layer_ids"] == [1, 7, 13, 19, 25]
    assert config["mask_token_id"] == 5 and not config["own_head"]
    with pytest.raises(ArtifactError):
        _config(target, {**metadata, "dflash.sample_from_anchor": False}, False)


def test_bf16_rounding_after_gguf_block_scales(tmp_path):
    # Q4_0 has signed scales and low-half/high-half nibbles. Q4_K additionally
    # stores an affine offset per 32 items. Exercise both sides of the split.
    q4 = struct.pack("<e", -0.125) + bytes(i | ((15 - i) << 4) for i in range(16))
    q8 = struct.pack("<e32b", 0.03125, *range(-16, 16))
    q4k = struct.pack("<ee", 0.25, 0.125) + bytes([3] * 4 + [2] * 4 + [0x23] * 4 + [0x71] * 128)
    path = write_gguf(
        tmp_path / "draft.gguf",
        [],
        [("a", 2, (32, 2), q4 * 2), ("b", 8, (32,), q8), ("c", 12, (256,), q4k)],
    )
    levels = list(range(16)) + list(reversed(range(16)))
    expected = [(i - 8) * -0.125 for i in levels] * 2
    with GgufModel(path) as source:
        assert tensor_source(source, "a").read_encoded is None
        assert source.read_values(source.tensor("a"), 17, 43).tolist() == expected[17:43]
        raw = b"".join(_chunks(source, [source.tensor(k) for k in "abc"]))
    expected += [i * 0.03125 for i in range(-16, 16)]
    expected += ([3 * 0.25 - 2 * 0.125] * 32 + [7 * 3 * 0.25 - 2 * 0.125] * 32) * 4
    assert raw == torch.tensor(expected, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("own", [False, True])
def test_official_and_adapt_projection_bindings(tmp_path, own):
    from tools.convert.add_dspark import _plan
    from tools.convert.sources.gguf import GGML_TYPES, GgufTensor

    # Plan full-size GGUF tensor regions without materializing a GB of weight data.
    class Draft:
        def __init__(self):
            self.tensors = {}

        def tensor(self, name):
            return self.tensors[name]

        def add(self, name, k, n=1):
            name += ".weight"
            self.tensors[name] = GgufTensor(name, GGML_TYPES[30], (k, n, 1, 1), tmp_path, 0, k * n * 2)

    source = Draft()
    source.add("fc", 10240, 2048)
    for key in ("enc.output_norm", "output_norm"):
        source.add(key, 2048)
    for key in ("markov_w1", "markov_w2"):
        source.add(key, 256, 130560)
    if own:
        source.add("mask_embd", 2048, 6)
        source.add("output", 2048, 130560)
    for i in range(5):
        p = f"blk.{i}."
        for key in ("attn_norm", "ffn_norm"):
            source.add(p + key, 2048)
        for key in ("attn_q_norm", "attn_k_norm"):
            source.add(p + key, 128)
        source.add(p + "attn_q", 2048, 4096)
        for key in ("attn_k", "attn_v"):
            source.add(p + key, 2048, 256)
        source.add(p + "attn_output", 4096, 2048)
        for key in ("ffn_gate", "ffn_up"):
            source.add(p + key, 2048, 8192)
        source.add(p + "ffn_down", 8192, 2048)
    _specs, bindings, uses, jobs = _plan(source, own)
    assert ("dspark/output_head" in bindings) == own
    assert ("dspark/mask_embedding" in bindings) == own
    assert any(u["input"] == "dspark/final_hidden" and u["parameter"] == "text/output_head" for u in uses)
    p = "dspark/layers/4/attention/"
    for name in ("key", "value"):
        assert bindings[p + name] == bindings[p + "context_" + name]
    key = bindings[p + "key"]["parts"][0]
    assert key["range"] == [4096 * 2048, 4352 * 2048]
    assert [t.name for t in jobs[key["object"]]] == [f"blk.4.attn_{a}.weight" for a in "qkv"]
    source.add("blk.3.attn_q", 2048, 4352)
    source.add("blk.3.attn_k", 2048, 128)
    source.add("blk.3.attn_v", 2048, 128)
    with pytest.raises(ArtifactError, match="QKV"):
        _plan(source, own)
