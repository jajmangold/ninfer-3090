# Written for NInfer-3090. NemoChonk text converter: config, dense tensors, MXFP4 MoE banks.
"""NemoChonk text converter: emitted config, direct (BF16/F32) tensors, and MXFP4 expert banks.

``build_model`` turns a safetensors checkpoint into the logical ``Model`` whose text config
is exactly the ``src/models/nemochonk/config.h`` contract (``architecture=nemochonk``,
``model_type=nemochonk_text``, ``streams=3``, every dimension, ``hybrid_layer_pattern``).
Tensor names, dtypes, and shape formulas are censused from the real checkpoint header
(``docs/maintainer/nemochonk-model.md``); the source-config field mapping is fixture-driven
until the real ``config.json`` census (slice S4).

Accounting is an allowlist: every source tensor must be emitted (direct, or folded into its
layer's stacked MXFP4 expert bank), dropped as a ``qscale_weight`` (counted in
``dropped_qscales`` when the caller supplies the list; 0 are emitted), or refused — never
dropped silently. Hard rule: the expert path must never dequantize or requantize; emission
copies the checkpoint's packed codes and UE8M0 scale bytes verbatim (``read_encoded`` +
``import_encoded``), in expert order, so the artifact planes memcmp-equal the checkpoint.

Expert shapes (census): per expert ``w1.weight`` U8 ``[I, latent//2]`` with ``w1.weight_scale``
``[I, latent//32]`` and ``w2.weight`` ``[latent, I//2]`` with ``w2.weight_scale``
``[latent, I//32]`` (real dims: w1 [4096,384] + [4096,24], w2 [768,2048] + [768,128]). The
logical banks stack them in expert order: w1 ``[E*I, latent]``, w2 ``[E*latent, I]``.

Shape note (inferred from the census, UNVERIFIED against the reference axes): GDP ``wk``/``wv``
and their convs carry ``gdp_householder`` copies of the q/v rows, matching the real shapes
([9216,3072] = 24·128·3) and ``w_beta`` ([72,3072] = 24·3).
"""

from __future__ import annotations

from math import isfinite
import re
import struct
from typing import Mapping

import torch

from .methods import cast_direct, import_encoded
from .model import Model, Parameter
from .recipe import Recipe
from .sources.logical import EncodedRows, LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source

MODEL_TYPE = "nemochonk_text"
ARCHITECTURE = "nemochonk"


class NemochonkError(ValueError):
    """A checkpoint/config this converter refuses (see the allowlist rule above)."""


def _positive(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise NemochonkError(f"{name}: expected a positive integer")
    return value


def _real(value, name: str) -> float:
    if type(value) not in (float, int):
        raise NemochonkError(f"{name}: expected a real value")
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise NemochonkError(f"{name}: not representable as F32") from error
    if not isfinite(result) or result <= 0:
        raise NemochonkError(f"{name}: expected positive finite F32")
    return result


def parse_pattern(pattern: str) -> list[tuple[int, str | None, str | None]]:
    """The grouping rule of ``config.cpp``: (slot index, attention, ffn) per physical layer."""
    if not isinstance(pattern, str) or not pattern:
        raise NemochonkError("hybrid_layer_pattern: expected a non-empty string")
    layers: list[tuple[int, str | None, str | None]] = []
    open_layer: list | None = None

    def flush():
        nonlocal open_layer
        if open_layer is not None:
            layers.append(tuple(open_layer))
            open_layer = None

    for index, slot in enumerate(pattern):
        if slot in "M*":
            flush()
            open_layer = [index, "gdp" if slot == "M" else "mqa", None]
        elif slot == "E":
            if open_layer is None:
                raise NemochonkError("hybrid_layer_pattern: E slot without an open attention layer")
            if open_layer[2] is not None:
                raise NemochonkError("hybrid_layer_pattern: second E slot for one layer")
            open_layer[2] = "moe"
        elif slot == "-":
            flush()
            layers.append((index, None, "dense"))
        else:
            raise NemochonkError(f"hybrid_layer_pattern: unknown symbol {slot!r}")
    flush()
    return layers


_NESTED_BLOCKS = ("gdp", "moe", "dsa", "residual")


def _is_nested_params(source: Mapping) -> bool:
    """True for the nested Mistral params.json schema (block keys or top-level ``dim``).

    Keyed on shape, not values: a malformed nested file (``gdp: null``) still enters
    flatten and refuses by dotted path instead of falling to the flat ``hidden_size``
    error.
    """
    return "dim" in source or any(key in source for key in _NESTED_BLOCKS)


def _leaf(source: Mapping, path: str):
    """Walk a dotted nested path; refusals name the nested path, not a flat key."""
    node = source
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise NemochonkError(f"{path}: missing in nested params")
        node = node[part]
    return node


def _flatten_nested_params(source: Mapping) -> dict:
    """Nested Mistral params.json -> the flat source dict ``text_config`` consumes.

    Every value is read from its named leaf (S4 census, maintainer doc); nothing is
    inferred. ``rms_norm_eps`` is not set here — top-level ``norm_eps`` passes through
    and the existing alias canonicalizes it. Extra nested leaves are ignored.
    """
    if "hidden_size" in source:
        raise NemochonkError(
            "source config: both flat (hidden_size) and nested (dim/blocks) keys "
            "present; refusing to guess"
        )
    gdp_dk = _leaf(source, "gdp.qk_head_dim")
    gdp_dv = _leaf(source, "gdp.v_head_dim")
    conv = _leaf(source, "gdp.conv_kernel_size")
    house = _leaf(source, "gdp.num_householder")
    qk_heads = _leaf(source, "gdp.n_qk_heads")
    v_heads = _leaf(source, "gdp.n_v_heads")
    if qk_heads != v_heads:
        raise NemochonkError(
            f"gdp heads: n_qk_heads={qk_heads!r} != n_v_heads={v_heads!r}; "
            "converter has one gdp_heads"
        )
    return {
        "hidden_size": _leaf(source, "dim"),
        "vocab_size": _leaf(source, "vocab_size"),
        "norm_eps": _leaf(source, "norm_eps"),
        "streams": _leaf(source, "residual.wide_residual.num_residuals"),
        "gdp_heads": qk_heads,
        "gdp_dk": gdp_dk,
        "gdp_dv": gdp_dv,
        "gdp_conv_kernel": conv,
        "gdp_householder": house,
        "mqa_q_heads": _leaf(source, "n_heads"),
        "mqa_kv_heads": _leaf(source, "n_kv_heads"),
        "mqa_head_dim": _leaf(source, "head_dim"),
        "indexer_heads": _leaf(source, "dsa.n_heads"),
        "indexer_dim": _leaf(source, "dsa.head_dim"),
        "indexer_topk": _leaf(source, "dsa.topk"),
        "experts": _leaf(source, "moe.num_experts"),
        "experts_per_token": _leaf(source, "moe.num_experts_per_tok"),
        "moe_latent": _leaf(source, "moe.expert_latent_dim"),
        "ffn_hidden": _leaf(source, "moe.expert_hidden_dim"),
        "dense_hidden": _leaf(source, "hidden_dim"),
        "routed_scale": _leaf(source, "moe.routed_scale"),
        "hybrid_layer_pattern": _leaf(source, "hybrid_layer_pattern"),
    }


def text_config(source: Mapping) -> dict:
    """Map a checkpoint-side config to the emitted contract of ``config.h`` (``config.cpp`` reads it back)."""
    if not isinstance(source, Mapping):
        raise NemochonkError("source config: expected an object")
    if _is_nested_params(source):
        source = _flatten_nested_params(source)
    streams = source.get("streams", 3)
    if type(streams) is not int:
        raise NemochonkError("streams: expected a positive integer")
    if streams != 3:
        raise NemochonkError("streams: the wide-residual spec fixes 3 streams")
    eps = source.get("rms_norm_eps", source.get("norm_eps"))
    result = {
        "architecture": ARCHITECTURE,
        "model_type": MODEL_TYPE,
        "hidden_size": _positive(source.get("hidden_size"), "hidden_size"),
        "vocab_size": _positive(source.get("vocab_size"), "vocab_size"),
        "rms_norm_eps": _real(eps, "rms_norm_eps"),
        "streams": 3,
        "gdp_heads": _positive(source.get("gdp_heads"), "gdp_heads"),
        "gdp_dk": _positive(source.get("gdp_dk"), "gdp_dk"),
        "gdp_dv": _positive(source.get("gdp_dv"), "gdp_dv"),
        "gdp_conv_kernel": _positive(source.get("gdp_conv_kernel"), "gdp_conv_kernel"),
        "gdp_householder": _positive(source.get("gdp_householder"), "gdp_householder"),
        "mqa_q_heads": _positive(source.get("mqa_q_heads"), "mqa_q_heads"),
        "mqa_kv_heads": _positive(source.get("mqa_kv_heads"), "mqa_kv_heads"),
        "mqa_head_dim": _positive(source.get("mqa_head_dim"), "mqa_head_dim"),
        "indexer_heads": _positive(source.get("indexer_heads"), "indexer_heads"),
        "indexer_dim": _positive(source.get("indexer_dim"), "indexer_dim"),
        "indexer_topk": _positive(source.get("indexer_topk"), "indexer_topk"),
        "experts": _positive(source.get("experts"), "experts"),
        "experts_per_token": _positive(source.get("experts_per_token"), "experts_per_token"),
        "moe_latent": _positive(source.get("moe_latent"), "moe_latent"),
        "ffn_hidden": _positive(source.get("ffn_hidden"), "ffn_hidden"),
        "dense_hidden": _positive(source.get("dense_hidden"), "dense_hidden"),
        "routed_scale": _real(source.get("routed_scale"), "routed_scale"),
    }
    pattern = source.get("hybrid_layer_pattern")
    parse_pattern(pattern if isinstance(pattern, str) else "")
    result["hybrid_layer_pattern"] = pattern
    return result


def is_nemochonk_source(config: Mapping) -> bool:
    """Checkpoint-side detection for the CLI branch (the emitted contract is checked on load)."""
    if not isinstance(config, Mapping):
        return False
    if config.get("model_type") == MODEL_TYPE or config.get("architecture") == ARCHITECTURE:
        return True
    if "hybrid_layer_pattern" in config:
        return True
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(
        isinstance(name, str) and "nemochonk" in name.lower() for name in architectures
    )


def _expected(config: dict):
    """(direct, qscales, expert_required, moe_prefixes).

    Direct rows are (source, logical, shape, dtype, inputs); ``expert_required`` maps each
    routed-expert U8 source tensor to its census shape; ``moe_prefixes`` lists
    ``(source prefix, slot index)`` per MoE layer for the expert-count scan.
    """
    h = config["hidden_size"]
    direct: list[tuple[str, str, tuple[int, ...], str, tuple[str, ...]]] = []
    qscales: list[tuple[str, tuple[int, ...]]] = []
    expert_required: dict[str, tuple[int, ...]] = {}
    moe_prefixes: list[tuple[str, int]] = []

    def put(source, logical, shape, dtype="BF16", inputs=()):
        direct.append((source, logical, tuple(shape), dtype, inputs))

    def put_qscale(source, shape):
        # Shape is [rows, K/32] of the mate weight; a K not divisible by 32 makes the
        # expected shape disagree with the checkpoint and the eager check refuses it.
        qscales.append((source, tuple(shape)))

    put("tok_embeddings.weight", "text/token_embedding", (config["vocab_size"], h))
    put("output.weight", "text/output_head", (config["vocab_size"], h), inputs=("text/final_hidden",))
    put("norm.weight", "text/final_norm", (h,))
    put("wide_residual_readout.read_logit", "text/readout_logit", (config["streams"],))

    for index, attention, ffn in parse_pattern(config["hybrid_layer_pattern"]):
        p = f"layers.{index}."
        L = f"text/layers/{index}"
        attn_in = (f"{L}/attention_input",)
        ffn_in = (f"{L}/ffn_input",)

        def connection(prefix, logical_prefix):
            put(prefix + "reader.read_logit", logical_prefix + "/reader", (3,))
            put(prefix + "writer.write_logit", logical_prefix + "/writer", (3,))
            put(prefix + "writer.discount.retention_logit", logical_prefix + "/discount", (3,))

        if attention == "gdp":
            heads, dk, dv = config["gdp_heads"], config["gdp_dk"], config["gdp_dv"]
            house, conv = config["gdp_householder"], config["gdp_conv_kernel"]
            q, v = heads * dk, heads * dv
            put(p + "attention.wq.weight", L + "/gdp/query", (q, h), inputs=attn_in)
            put(p + "attention.wk.weight", L + "/gdp/key", (q * house, h), inputs=attn_in)
            put(p + "attention.wv.weight", L + "/gdp/value", (v * house, h), inputs=attn_in)
            put(p + "attention.wo_gate.weight", L + "/gdp/output_gate", (v, h), inputs=attn_in)
            put(p + "attention.wo.weight", L + "/gdp/output", (h, v), inputs=attn_in)
            put(p + "attention.q_conv1d.weight", L + "/gdp/q_conv", (q, conv), inputs=attn_in)
            put(p + "attention.k_conv1d.weight", L + "/gdp/k_conv", (q * house, conv), inputs=attn_in)
            put(p + "attention.v_conv1d.weight", L + "/gdp/v_conv", (v * house, conv), inputs=attn_in)
            put(p + "attention.w_beta.weight", L + "/gdp/beta", (heads * house, h), inputs=attn_in)
            put(p + "attention.w_decay.weight", L + "/gdp/decay", (heads, h), inputs=attn_in)
            put(p + "attention.decay.A_log", L + "/gdp/decay_a_log", (heads,))
            put(p + "attention.decay.dt_bias", L + "/gdp/decay_dt_bias", (heads,))
            put(p + "attention.o_norm.weight", L + "/gdp/output_norm", (v,))
        elif attention == "mqa":
            rows_q = config["mqa_q_heads"] * config["mqa_head_dim"]
            rows_kv = config["mqa_kv_heads"] * config["mqa_head_dim"]
            put(p + "attention.wq.weight", L + "/attention/query", (rows_q, h), inputs=attn_in)
            put(p + "attention.wk.weight", L + "/attention/key", (rows_kv, h), inputs=attn_in)
            put(p + "attention.wv.weight", L + "/attention/value", (rows_kv, h), inputs=attn_in)
            put(p + "attention.wo.weight", L + "/attention/output", (h, rows_q), inputs=attn_in)
            put_qscale(p + "attention.wq.qscale_weight", (rows_q, h // 32))
            put_qscale(p + "attention.wk.qscale_weight", (rows_kv, h // 32))
            put_qscale(p + "attention.wv.qscale_weight", (rows_kv, h // 32))
            put_qscale(p + "attention.wo.qscale_weight", (h, rows_q // 32))
            idx_q = config["indexer_heads"] * config["indexer_dim"]
            put(p + "attention.indexer.wq_b.weight", L + "/attention/indexer/query", (idx_q, h), inputs=attn_in)
            put_qscale(p + "attention.indexer.wq_b.qscale_weight", (idx_q, h // 32))
            put(p + "attention.indexer.wk.weight", L + "/attention/indexer/key", (config["indexer_dim"], h), inputs=attn_in)
            put(p + "attention.indexer.weights_proj.weight", L + "/attention/indexer/weights", (config["indexer_heads"], h), inputs=attn_in)
            put(p + "attention.indexer.k_norm.weight", L + "/attention/indexer/k_norm", (config["indexer_dim"],))
            put(p + "attention.indexer.k_norm.bias", L + "/attention/indexer/k_norm_bias", (config["indexer_dim"],))
            put(p + "attention.indexer.q_input_norm.weight", L + "/attention/indexer/q_input_norm", (h,))
            put(p + "attention.indexer.q_input_norm.bias", L + "/attention/indexer/q_input_norm_bias", (h,))
        if attention is not None:
            put(p + "attention_norm.weight", L + "/attention_norm", (h,))
            connection(p + "attention_connection.", L + "/attention_connection")
        if ffn == "moe":
            latent, ffn_hidden = config["moe_latent"], config["ffn_hidden"]
            put(p + "ffn_norm.weight", L + "/ffn_norm", (h,))
            connection(p + "ffn_connection.", L + "/ffn_connection")
            put(p + "gate.weight", L + "/moe/router", (config["experts"], h), inputs=ffn_in)
            put(p + "router_biases", L + "/moe/router_biases", (config["experts"],), dtype="F32")
            put(p + "routed_expert_down_proj.weight", L + "/moe/down_projection", (latent, h), inputs=ffn_in)
            put(p + "routed_expert_up_proj.weight", L + "/moe/up_projection", (h, latent), inputs=ffn_in)
            put(p + "routed_expert_norm.weight", L + "/moe/expert_norm", (latent,))
            put(p + "shared_experts.w1.weight", L + "/moe/shared/w1", (ffn_hidden, h), inputs=ffn_in)
            put(p + "shared_experts.w2.weight", L + "/moe/shared/w2", (h, ffn_hidden), inputs=ffn_in)
            put_qscale(p + "shared_experts.w1.qscale_weight", (ffn_hidden, h // 32))
            put_qscale(p + "shared_experts.w2.qscale_weight", (h, ffn_hidden // 32))
            put(p + "shortcut_moe_pre_norm.weight", L + "/moe/pre_norm", (h,))
            put(p + "shortcut_moe_reader.read_logit", L + "/moe/shortcut_reader", (config["streams"],))
            moe_prefixes.append((p, index))
            for e in range(config["experts"]):
                expert_required[p + f"experts.{e}.w1.weight"] = (ffn_hidden, latent // 2)
                expert_required[p + f"experts.{e}.w1.weight_scale"] = (ffn_hidden, latent // 32)
                expert_required[p + f"experts.{e}.w2.weight"] = (latent, ffn_hidden // 2)
                expert_required[p + f"experts.{e}.w2.weight_scale"] = (latent, ffn_hidden // 32)
        elif ffn == "dense":
            dense = config["dense_hidden"]
            put(p + "ffn_norm.weight", L + "/ffn_norm", (h,))
            connection(p + "ffn_connection.", L + "/ffn_connection")
            put(p + "ffn.ffn.w1.weight", L + "/mlp/w1", (dense, h), inputs=ffn_in)
            put(p + "ffn.ffn.w2.weight", L + "/mlp/w2", (h, dense), inputs=ffn_in)
            put_qscale(p + "ffn.ffn.w1.qscale_weight", (dense, h // 32))
            put_qscale(p + "ffn.ffn.w2.qscale_weight", (h, dense // 32))
    return direct, qscales, expert_required, moe_prefixes


_DIRECT_FORMATS = {"BF16": "bf16", "F32": "fp32"}

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _mxfp4_values(words: EncodedRows, rows: int, k: int) -> torch.Tensor:
    """Logical FP32 values of MXFP4 rows: E2M1 LUT (low nibble first) x 2^(byte-127)."""
    codes = torch.stack((words.codes & 15, words.codes >> 4), dim=-1).reshape(rows, k)
    values = torch.tensor(_E2M1_VALUES, dtype=torch.float32)[codes.long()]
    multipliers = torch.pow(2.0, words.scales.float() - 127.0).repeat_interleave(32, dim=1)
    return values * multipliers


def _expert_bank_source(
    store: SafetensorsSource,
    prefix: str,
    part: str,
    *,
    experts: int,
    rows_per_expert: int,
    k: int,
) -> LogicalSource:
    """Stacked MXFP4 bank source: expert rows concatenated in expert order.

    ``read_encoded`` returns the checkpoint's packed code/scale words verbatim (the emission
    path); ``read_values`` decodes the same words for logical-value reads only.
    """
    names = [
        (f"{prefix}experts.{e}.{part}.weight", f"{prefix}experts.{e}.{part}.weight_scale")
        for e in range(experts)
    ]
    total = experts * rows_per_expert
    label = f"{store.path}:{prefix}experts.*.{part} (mxfp4 bank [{total},{k}])"

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin <= end <= total:
            raise ValueError(f"{label}: invalid encoded rows [{begin},{end})")
        if begin == end:
            return EncodedRows(
                "mxfp4",
                torch.empty((0, k // 2), dtype=torch.uint8),
                torch.empty((0, k // 32), dtype=torch.uint8),
            )
        code_parts: list[torch.Tensor] = []
        scale_parts: list[torch.Tensor] = []
        cursor = begin
        while cursor < end:
            expert, local = divmod(cursor, rows_per_expert)
            take = min(end - cursor, rows_per_expert - local)
            weight, scale = names[expert]
            for source_name, expected in (
                (weight, (rows_per_expert, k // 2)),
                (scale, (rows_per_expert, k // 32)),
            ):
                info = store.describe(source_name)
                if info.shape != expected or info.dtype != "U8":
                    raise ValueError(
                        f"{source_name}: expected U8{expected}, got {info.dtype}{info.shape}"
                    )
            code_parts.append(
                store.read_flat(weight, local * (k // 2), (local + take) * (k // 2)).reshape(
                    take, k // 2
                )
            )
            scale_parts.append(
                store.read_flat(scale, local * (k // 32), (local + take) * (k // 32)).reshape(
                    take, k // 32
                )
            )
            cursor += take
        codes = code_parts[0] if len(code_parts) == 1 else torch.cat(code_parts)
        scales = scale_parts[0] if len(scale_parts) == 1 else torch.cat(scale_parts)
        return EncodedRows("mxfp4", codes, scales)

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, (end + k - 1) // k
        words = encoded(first, last)
        return _mxfp4_values(words, last - first, k).reshape(-1)[
            begin - first * k : end - first * k
        ]

    return LogicalSource((total, k), label, read, encoded)


def build_model(
    store: SafetensorsSource,
    source_config: Mapping | None = None,
    *,
    dropped_qscales: list[str] | None = None,
) -> Model:
    """The logical text model of a NemoChonk safetensors checkpoint (config + dense + MoE banks).

    ``source_config`` defaults to the checkpoint's ``config.json`` beside the weights.
    ``dropped_qscales``, when supplied, receives the sorted ``qscale_weight`` names dropped
    (counted, never emitted). Every source tensor must be emitted (direct or into its expert
    bank), counted dropped, or refused.
    """
    config = text_config(store.config if source_config is None else source_config)
    direct, qscales, expert_required, moe_prefixes = _expected(config)
    required = {name: (shape, dtype) for name, _, shape, dtype, _ in direct}
    required.update({name: (shape, "F32") for name, shape in qscales})
    required.update({name: (shape, "U8") for name, shape in expert_required.items()})
    present = set(store.weight_map)
    expected_experts = config["experts"]
    for prefix, _index in moe_prefixes:
        indices = {
            int(match.group(1))
            for name in present
            if name.startswith(prefix + "experts.")
            for match in [re.match(re.escape(prefix) + r"experts\.(\d+)\.", name)]
            if match
        }
        if indices and indices != set(range(expected_experts)):
            raise NemochonkError(
                f"{prefix}experts: expert count {sorted(indices)} does not match "
                f"config experts={expected_experts}"
            )
    unknown = sorted(present - set(required))
    if unknown:
        raise NemochonkError(
            f"unknown source tensor(s): {unknown[:5]}"
            + (f" (+{len(unknown) - 5} more)" if len(unknown) > 5 else "")
            + "; only the text allowlist (plus counted qscale_weight drops) converts here"
        )
    missing = sorted(set(required) - present)
    if missing:
        raise NemochonkError(
            f"missing source tensor(s): {missing[:5]}"
            + (f" (+{len(missing) - 5} more)" if len(missing) > 5 else "")
        )
    for name, (shape, dtype) in sorted(required.items()):
        info = store.describe(name)
        if tuple(info.shape) != shape:
            raise NemochonkError(f"{name}: expected source shape {shape}, got {tuple(info.shape)}")
        if info.dtype != dtype:
            raise NemochonkError(f"{name}: expected source dtype {dtype}, got {info.dtype}")
    if dropped_qscales is not None:
        dropped_qscales.extend(sorted(name for name, _ in qscales))
    model = Model({"text": {"config": config}})
    for source, logical, shape, dtype, inputs in direct:
        model.add(
            Parameter(
                logical,
                shape,
                tensor_source(store, source, shape),
                inputs=inputs,
                direct_format=_DIRECT_FORMATS[dtype],
            )
        )
    latent, ffn_hidden = config["moe_latent"], config["ffn_hidden"]
    for prefix, index in moe_prefixes:
        layer = f"text/layers/{index}"
        for part, rows_per_expert, k in (
            ("w1", ffn_hidden, latent),
            ("w2", latent, ffn_hidden),
        ):
            shape = (expected_experts * rows_per_expert, k)
            model.add(
                Parameter(
                    f"{layer}/moe/experts/{part}",
                    shape,
                    _expert_bank_source(
                        store,
                        prefix,
                        part,
                        experts=expected_experts,
                        rows_per_expert=rows_per_expert,
                        k=k,
                    ),
                    inputs=(f"{layer}/ffn_input",),
                    direct_format="mxfp4",
                )
            )
    return model


def nemochonk_direct(model: Model, recipe: Recipe, sources: Mapping | None = None) -> None:
    """Store every tensor exactly as in the checkpoint.

    Direct tensors use ``cast_direct``; the MXFP4 expert banks use ``import_encoded`` so
    their packed codes and scale bytes land in the artifact verbatim (see the module rule).
    """
    if model.config.get("model_type") != MODEL_TYPE:
        raise NemochonkError("this recipe requires the NemoChonk text model")
    for name, parameter in model.parameters.items():
        if parameter.source.read_encoded is not None:
            recipe.assign(name, format="mxfp4", method=import_encoded)
        else:
            recipe.assign(name, format=parameter.direct_format, method=cast_direct)
