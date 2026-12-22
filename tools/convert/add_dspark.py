"""Append a MiniCPM5 DSpark GGUF to a text artifact, writing a new BF16 reference artifact.

Run python -m tools.convert.add_dspark BASE.ninfer DRAFT.gguf OUTPUT.ninfer.
Decode quantized blocks with their stored scales, then round once to BF16.
The fixed-width greedy drafter does not use the optional confidence projection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, ResourceSpec, TensorObject, TensorSpec
from tools.artifact.writer import ArtifactWriter

from .sources.gguf import GgufModel


def _config(target, metadata, own):
    if (
        target.get("model_type"),
        target.get("hidden_size"),
        target.get("vocab_size"),
        target.get("num_hidden_layers"),
    ) != ("minicpm5_text", 2048, 130560, 28):
        raise ArtifactError("expected a MiniCPM5 15B text artifact")
    required = {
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
    }
    for key, value in required.items():
        if metadata.get(key) != value:
            raise ArtifactError(f"unsupported MiniCPM5 DSpark metadata {key}={metadata.get(key)}")
    return {
        "architectures": ["MiniCPM5DSparkDraftModel"],
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "intermediate_size": 8192,
        "max_position_embeddings": metadata["dflash.context_length"],
        "rms_norm_eps": metadata["dflash.attention.layer_norm_rms_epsilon"],
        "rope_parameters": {"rope_theta": metadata["dflash.rope.freq_base"]},
        "layer_types": ["full_attention"] * 5,
        "dflash_config": {
            # GGUF names layer inputs. The target tap runs after the preceding layer.
            "target_layer_ids": [i - 1 for i in metadata["dflash.target_layers"]],
            "mask_token_id": metadata["tokenizer.ggml.mask_token_id"],
            "own_head": own,
            "block_size": 7,
            "markov_rank": 256,
        },
    }


def _plan(source, own):
    specs, bindings, uses, jobs = [], {}, [], {}

    def use(parameter, input_name):
        uses.append({"parameter": parameter, "input": input_name, "activation_policy": "A16Only"})

    def group(prefix, names, sources, shape, input_name=None):
        tensors = [source.tensor(name + ".weight") for name in sources]
        if sum(t.rows for t in tensors) != (shape[0] if len(shape) == 2 else 1) or any(
            t.row_elems != shape[-1] or any(d != 1 for d in t.ne[2:]) for t in tensors
        ):
            raise ArtifactError(f"unexpected dimensions for {sources}")
        obj = prefix + names[0]
        specs.append(TensorSpec(obj, shape, "bf16", "contiguous_le_v1"))
        jobs[obj] = tensors
        begin = 0
        for name, tensor in zip(names, tensors, strict=True):
            parameter = prefix + name
            end = begin + tensor.elements
            bindings[parameter] = (
                {"object": obj}
                if len(tensors) == 1
                else {"parts": [{"object": obj, "range": [begin, end]}]}
            )
            if input_name:
                use(parameter, prefix + input_name)
            begin = end

    def add(prefix, name, key, shape, input_name=None):
        group(prefix, [name], [key], shape, input_name)

    root = "dspark/"
    use("text/output_head", root + "final_hidden")
    add(root, "feature_projection", "fc", (2048, 10240), "target_features")
    add(root, "context_norm", "enc.output_norm", (2048,))
    add(root, "final_norm", "output_norm", (2048,))
    for idx in (1, 2):
        add(root, f"markov_w{idx}", f"markov_w{idx}", (130560, 256))
    if own:
        add(root, "mask_embedding", "mask_embd", (6, 2048))
        add(root, "output_head", "output", (130560, 2048), "final_hidden")
    for i in range(5):
        p, g = f"dspark/layers/{i}/", f"blk.{i}."
        add(p, "input_norm", g + "attn_norm", (2048,))
        add(p, "post_attention_norm", g + "ffn_norm", (2048,))
        qkv = ["attention/query", "attention/key", "attention/value"]
        keys = [g + "attn_" + role for role in "qkv"]
        if [source.tensor(k + ".weight").rows for k in keys] != [4096, 256, 256]:
            raise ArtifactError(f"invalid QKV split at layer {i}")
        group(p, qkv, keys, (4608, 2048), "query_projection_input")
        for role in ("key", "value"):
            param = p + "attention/context_" + role
            bindings[param] = bindings[p + "attention/" + role]
            use(param, root + "context_input")
        add(p, "attention/query_norm", g + "attn_q_norm", (128,))
        add(p, "attention/key_norm", g + "attn_k_norm", (128,))
        add(p, "attention/output", g + "attn_output", (2048, 4096), "attention_output")
        if source.tensor(g + "ffn_gate.weight").rows != 8192:
            raise ArtifactError(f"invalid FFN split at layer {i}")
        group(p, ["mlp/gate", "mlp/up"], [g + "ffn_gate", g + "ffn_up"], (16384, 2048), "mlp_input")
        add(p, "mlp/down", g + "ffn_down", (2048, 8192), "mlp_product")
    extra = set(source.tensors) - {t.name for ts in jobs.values() for t in ts}
    if extra - {"conf_proj.weight", "conf_proj.bias"}:
        raise ArtifactError(f"unexpected DSpark tensors: {sorted(extra)}")
    return specs, bindings, uses, jobs


def _chunks(source, tensors):
    for tensor in tensors:
        for start in range(0, tensor.elements, 1 << 22):
            values = source.read_values(tensor, start, min(start + (1 << 22), tensor.elements))
            yield values.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()


def add_dspark(base_path: Path, draft_path: Path, output: Path):
    if output.resolve() in (base_path.resolve(), draft_path.resolve()):
        raise ArtifactError("output must be a separate artifact")
    with Artifact(base_path) as base, GgufModel(draft_path) as source:
        d = base.directory
        if "dspark" in d.components:
            raise ArtifactError("base already has a DSpark component")
        own = "output.weight" in source.tensors
        config = _config(d.components["text"]["config"], source.metadata, own)
        specs, bindings, uses, jobs = _plan(source, own)
        base_specs = [
            TensorSpec(o.id, o.shape, o.format, o.layout)
            if isinstance(o, TensorObject)
            else ResourceSpec(o.id, o.bytes, o.encoding)
            for o in d.objects
        ]
        with ArtifactWriter(
            output,
            base_specs + specs,
            components={**d.components, "dspark": {"config": config, "target": "text"}},
            bindings={**d.bindings, **bindings},
            uses=[*d.uses, *uses],
            metadata=d.metadata,
            provenance={**d.provenance, "dspark_gguf": draft_path.name},
        ) as writer:
            for obj in d.objects:
                writer.write_object(obj.id, base.iter_object(obj.id))
            for name, tensors in jobs.items():
                writer.write_object(name, _chunks(source, tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "draft", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    add_dspark(args.base, args.draft, args.output)
