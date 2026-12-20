"""A tiny synthetic NemoChonk safetensors checkpoint with the real tensor names at toy shapes.

Tensor names, dtypes, and shape formulas are censused from the real subset checkpoint
(``/srv/nvme-data/nemochonk-partial/subset.safetensors`` header, 2026-12-20): globals are
``tok_embeddings.weight`` / ``output.weight`` / ``norm.weight`` /
``wide_residual_readout.read_logit``; physical layers are ``layers.{slot}.`` with the pattern
grouping of ``src/models/nemochonk/config.cpp`` (an ``M``/``*`` slot opens a layer, a following
``E`` slot joins it as the MoE FFN, ``-`` is a standalone dense FFN). Toy pattern ``ME-M*E-``
covers every combination: layer 0 GDP+MoE, layer 2 dense, layer 3 GDP only, layer 4 MQA+MoE,
layer 6 dense. ``qscale_weight`` F32 tensors are present exactly as in the checkpoint (the
converter drops and counts them); routed ``experts.*`` U8 tensors are hand-packed MXFP4
(E2M1 codes low-nibble-first + UE8M0 scale bytes, slice S3) and included by default, so a
conversion fixture is complete: an expert tensor missing from it is a refusal case (``drop``).
"""

from __future__ import annotations

import json
from pathlib import Path
import zlib

import torch
from safetensors.torch import save_file

HIDDEN, VOCAB, EPS, STREAMS = 64, 128, 1e-5, 3
GDP_HEADS, GDP_DK, GDP_DV, GDP_CONV, GDP_HOUSE = 4, 16, 8, 4, 2
MQA_Q, MQA_KV, MQA_DIM = 4, 1, 16
IDX_HEADS, IDX_DIM, IDX_TOPK = 2, 8, 16
EXPERTS, TOP_K, LATENT, FFN_HIDDEN, DENSE_HIDDEN = 4, 2, 32, 64, 96
ROUTED_SCALE = 3.16
PATTERN = "ME-M*E-"

# Hand-packed MXFP4 expert bytes (slice S3 bars): every scale byte below must
# reach the artifact verbatim, and the code pattern plants both nibbles,
# negative codes (indices 8..15, incl. -0.0 at 8 and -6 at 15), +6 (index 7),
# and all-zero rows.
MXFP4_SCALE_BYTES = (62, 90, 103, 104, 125, 127)
_MXFP4_ROW0 = (0, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 8)


def _expert_codes(expert: int, part: str, rows: int, k: int) -> torch.Tensor:
    """Packed U8 E2M1 codes [rows, k//2], low nibble first, with planted specials."""
    cols = torch.arange(k)
    idx = (torch.arange(rows).unsqueeze(1) * 7 + cols.unsqueeze(0) * 3 + expert * 5) % 16
    if rows > 2:
        idx[0, : min(16, k)] = torch.tensor(_MXFP4_ROW0[: min(16, k)])
    if expert == 1 and part == "w1" and rows > 2:
        idx[1:3] = 0  # all-zero block (zero codes, nonzero scales still decode to 0)
    if expert == 2 and part == "w2":
        idx[0] = 0
    lo, hi = idx[:, 0::2], idx[:, 1::2]
    return (lo | (hi << 4)).to(torch.uint8)


def _expert_scales(expert: int, part: str, rows: int, groups: int) -> torch.Tensor:
    """UE8M0 scale bytes [rows, groups] cycling MXFP4_SCALE_BYTES (all six used)."""
    flat = torch.arange(rows * groups)
    offset = expert * 3 + (0 if part == "w1" else 1)
    table = torch.tensor(MXFP4_SCALE_BYTES, dtype=torch.uint8)
    return table[(flat + offset) % len(MXFP4_SCALE_BYTES)].reshape(rows, groups)


def source_config() -> dict:
    """The fixture's checkpoint-side config (flat; the converter maps it to the emitted contract)."""
    return {
        "architectures": ["NemoChonkForCausalLM"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "norm_eps": EPS,
        "streams": STREAMS,
        "gdp_heads": GDP_HEADS,
        "gdp_dk": GDP_DK,
        "gdp_dv": GDP_DV,
        "gdp_conv_kernel": GDP_CONV,
        "gdp_householder": GDP_HOUSE,
        "mqa_q_heads": MQA_Q,
        "mqa_kv_heads": MQA_KV,
        "mqa_head_dim": MQA_DIM,
        "indexer_heads": IDX_HEADS,
        "indexer_dim": IDX_DIM,
        "indexer_topk": IDX_TOPK,
        "experts": EXPERTS,
        "experts_per_token": TOP_K,
        "moe_latent": LATENT,
        "ffn_hidden": FFN_HIDDEN,
        "dense_hidden": DENSE_HIDDEN,
        "routed_scale": ROUTED_SCALE,
        "hybrid_layer_pattern": PATTERN,
    }


def nested_source_config() -> dict:
    """The fixture's checkpoint-side config in the real nested params.json schema (#79 S6).

    Same toy dimensions as ``source_config()`` so the nested path must emit exactly the
    flat path's contract. Traps planted deliberately: ``dim != hidden_dim`` (trap B —
    ``hidden_size`` reads ``dim``, ``dense_hidden`` reads ``hidden_dim``);
    ``dsa.norm_eps = 1e-6`` differs from top-level ``norm_eps`` (the alias must read the
    top-level leaf only); an ``mtp.dsa`` stub with different values (wrong-block pin);
    inert ``vision_encoder``/``mtp``/``quantization`` leaves prove unknowns are ignored.
    """
    return {
        "dim": HIDDEN,
        "hidden_dim": DENSE_HIDDEN,
        "vocab_size": VOCAB,
        "norm_eps": EPS,
        "hybrid_layer_pattern": PATTERN,
        "n_heads": MQA_Q,
        "n_kv_heads": MQA_KV,
        "head_dim": MQA_DIM,
        "gdp": {
            "n_qk_heads": GDP_HEADS,
            "n_v_heads": GDP_HEADS,
            "qk_head_dim": GDP_DK,
            "v_head_dim": GDP_DV,
            "conv_kernel_size": GDP_CONV,
            "num_householder": GDP_HOUSE,
        },
        "dsa": {
            "n_heads": IDX_HEADS,
            "head_dim": IDX_DIM,
            "topk": IDX_TOPK,
            "norm_eps": 1e-6,
        },
        "moe": {
            "num_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "expert_latent_dim": LATENT,
            "expert_hidden_dim": FFN_HIDDEN,
            "routed_scale": ROUTED_SCALE,
        },
        "residual": {"wide_residual": {"num_residuals": STREAMS}},
        "mtp": {"dsa": {"n_heads": 99, "head_dim": 99, "topk": 99, "norm_eps": 9e-9}},
        "vision_encoder": {"depth": 2},
        "quantization": {"bits": 4},
    }


def _value(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    if dtype is torch.uint8:
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.int64).to(torch.uint8)
    return torch.randn(shape, generator=gen).to(dtype)


def _layers() -> list[tuple[int, str | None, str | None]]:
    """(index, attention, ffn) per physical layer, mirroring parse_pattern in config.cpp."""
    out, open_layer = [], None
    for i, slot in enumerate(PATTERN):
        if slot in "M*":
            if open_layer is not None:
                out.append(open_layer)
            open_layer = [i, "gdp" if slot == "M" else "mqa", None]
        elif slot == "E":
            open_layer[2] = "moe"
        else:
            if open_layer is not None:
                out.append(tuple(open_layer))
                open_layer = None
            out.append((i, None, "dense"))
    if open_layer is not None:
        out.append(tuple(open_layer))
    return out


def tensors(
    *,
    include_experts: bool = True,
    drop: tuple[str, ...] = (),
    replace: dict[str, torch.Tensor] | None = None,
    extra: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Real checkpoint tensor names at toy shapes; ``drop``/``replace``/``extra`` corrupt it for refusals."""
    h = HIDDEN
    out: dict[str, torch.Tensor] = {}

    def add(name, shape, dtype=torch.bfloat16):
        out[name] = _value(name, tuple(shape), dtype)

    add("tok_embeddings.weight", (VOCAB, h))
    add("output.weight", (VOCAB, h))
    add("norm.weight", (h,))
    add("wide_residual_readout.read_logit", (STREAMS,))

    def connection(prefix):
        add(prefix + "reader.read_logit", (STREAMS,))
        add(prefix + "writer.write_logit", (STREAMS,))
        add(prefix + "writer.discount.retention_logit", (STREAMS,))

    for index, attention, ffn in _layers():
        p = f"layers.{index}."
        if attention == "gdp":
            q = GDP_HEADS * GDP_DK
            v = GDP_HEADS * GDP_DV
            add(p + "attention.wq.weight", (q, h))
            add(p + "attention.wk.weight", (q * GDP_HOUSE, h))
            add(p + "attention.wv.weight", (v * GDP_HOUSE, h))
            add(p + "attention.wo_gate.weight", (v, h))
            add(p + "attention.wo.weight", (h, v))
            add(p + "attention.q_conv1d.weight", (q, GDP_CONV))
            add(p + "attention.k_conv1d.weight", (q * GDP_HOUSE, GDP_CONV))
            add(p + "attention.v_conv1d.weight", (v * GDP_HOUSE, GDP_CONV))
            add(p + "attention.w_beta.weight", (GDP_HEADS * GDP_HOUSE, h))
            add(p + "attention.w_decay.weight", (GDP_HEADS, h))
            add(p + "attention.decay.A_log", (GDP_HEADS,))
            add(p + "attention.decay.dt_bias", (GDP_HEADS,))
            add(p + "attention.o_norm.weight", (v,))
        elif attention == "mqa":
            rows_q, rows_kv = MQA_Q * MQA_DIM, MQA_KV * MQA_DIM
            add(p + "attention.wq.weight", (rows_q, h))
            add(p + "attention.wk.weight", (rows_kv, h))
            add(p + "attention.wv.weight", (rows_kv, h))
            add(p + "attention.wo.weight", (h, rows_q))
            add(p + "attention.wq.qscale_weight", (rows_q, h // 32), torch.float32)
            add(p + "attention.wk.qscale_weight", (rows_kv, h // 32), torch.float32)
            add(p + "attention.wv.qscale_weight", (rows_kv, h // 32), torch.float32)
            add(p + "attention.wo.qscale_weight", (h, rows_q // 32), torch.float32)
            idx_q = IDX_HEADS * IDX_DIM
            add(p + "attention.indexer.wq_b.weight", (idx_q, h))
            add(p + "attention.indexer.wq_b.qscale_weight", (idx_q, h // 32), torch.float32)
            add(p + "attention.indexer.wk.weight", (IDX_DIM, h))
            add(p + "attention.indexer.weights_proj.weight", (IDX_HEADS, h))
            add(p + "attention.indexer.k_norm.weight", (IDX_DIM,))
            add(p + "attention.indexer.k_norm.bias", (IDX_DIM,))
            add(p + "attention.indexer.q_input_norm.weight", (h,))
            add(p + "attention.indexer.q_input_norm.bias", (h,))
        if attention is not None:
            add(p + "attention_norm.weight", (h,))
            connection(p + "attention_connection.")
        if ffn == "moe":
            add(p + "ffn_norm.weight", (h,))
            connection(p + "ffn_connection.")
            add(p + "gate.weight", (EXPERTS, h))
            add(p + "router_biases", (EXPERTS,), torch.float32)
            add(p + "routed_expert_down_proj.weight", (LATENT, h))
            add(p + "routed_expert_up_proj.weight", (h, LATENT))
            add(p + "routed_expert_norm.weight", (LATENT,))
            add(p + "shared_experts.w1.weight", (FFN_HIDDEN, h))
            add(p + "shared_experts.w2.weight", (h, FFN_HIDDEN))
            add(p + "shared_experts.w1.qscale_weight", (FFN_HIDDEN, h // 32), torch.float32)
            add(p + "shared_experts.w2.qscale_weight", (h, FFN_HIDDEN // 32), torch.float32)
            add(p + "shortcut_moe_pre_norm.weight", (h,))
            add(p + "shortcut_moe_reader.read_logit", (STREAMS,))
            if include_experts:
                for e in range(EXPERTS):
                    # Census shapes: w1 U8 [I, latent//2] + scales [I, latent//32];
                    # w2 U8 [latent, I//2] + scales [latent, I//32] (real: w1 [4096,384]
                    # + [4096,24], w2 [768,2048] + [768,128]).
                    out[p + f"experts.{e}.w1.weight"] = _expert_codes(e, "w1", FFN_HIDDEN, LATENT)
                    out[p + f"experts.{e}.w1.weight_scale"] = _expert_scales(
                        e, "w1", FFN_HIDDEN, LATENT // 32
                    )
                    out[p + f"experts.{e}.w2.weight"] = _expert_codes(e, "w2", LATENT, FFN_HIDDEN)
                    out[p + f"experts.{e}.w2.weight_scale"] = _expert_scales(
                        e, "w2", LATENT, FFN_HIDDEN // 32
                    )
        elif ffn == "dense":
            add(p + "ffn_norm.weight", (h,))
            connection(p + "ffn_connection.")
            add(p + "ffn.ffn.w1.weight", (DENSE_HIDDEN, h))
            add(p + "ffn.ffn.w2.weight", (h, DENSE_HIDDEN))
            add(p + "ffn.ffn.w1.qscale_weight", (DENSE_HIDDEN, h // 32), torch.float32)
            add(p + "ffn.ffn.w2.qscale_weight", (h, DENSE_HIDDEN // 32), torch.float32)
    for name in drop:
        out.pop(name, None)
    out.update(replace or {})
    out.update(extra or {})
    return out


def write(
    path: Path,
    *,
    config: dict | None = None,
    config_name: str = "config.json",
    include_experts: bool = True,
    drop: tuple[str, ...] = (),
    replace: dict[str, torch.Tensor] | None = None,
    extra: dict[str, torch.Tensor] | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / config_name).write_text(json.dumps(config or source_config()))
    save_file(
        tensors(include_experts=include_experts, drop=drop, replace=replace, extra=extra),
        path / "model.safetensors",
    )
    return path
