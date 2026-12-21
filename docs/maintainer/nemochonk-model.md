# NemoChonk (`nemochonk`) model

Status: **config/pattern binding, text converter, real-subset structural
census, parameter binding, Engine dispatch recognition, the #77
merge, and the S8 placement prototype landed (S1–S8)**. S7b:
`is_nemochonk(Reader)` + registry pair (`Architecture::NemoChonk`)
route a NemoChonk artifact to an explicit refusal. S8 prep merged
`feature/77-moe-situ-mxfp4` (moe_situ MXFP4 consumer + bank binding +
F1 scrub) into this branch; S8a binds a real converter-emitted toy
artifact (`toy_artifact.ninfer` fixture) through `bind_parameters` —
the D-033 falsifier passes unchanged. S8 (placement prototype): every
census spec carries a `ParamFamily` and `bind_parameters` /
`bind_moe_layer_weights` accept a `PlacementPolicy` (family →
residency, all-Device default, so existing binding is unchanged);
`Binder::finish()` plan accounting over the toy artifact proves both
the default plan (95 device objects, pinned empty) and a prototype
policy (expert banks Pinned: exactly the 4 bank objects in the pinned
block). Still no Engine materialization/forward: producing a
`LoadPlan`/materializing, GPU count/topology, and any production
residency default flip remain gated on the residency decision and
#68. This page is the
mathematical authority for the `src/models/nemochonk` binding and
`tools/convert/nemochonk.py` converter, following the structure of
`inkling2-model.md`. Tracking: `agents/nemocronk` #79 (P1.1); companion
contracts and the SM70 prototype measurements live in that repo
(`docs/WIDE_RESIDUAL.md`, `docs/GDP_CONTRACT.md`, `docs/MQA_CONTRACT.md`,
`docs/SHORTCUT_MOE.md`, `docs/ANALYSIS.md`, `docs/SCOPE.md`).

Mistral's NemoChonk-Nano-95B-A7B-Preview is a 95.2B-total / ~6.7B-active
hybrid decoder: 72 sublayers mixing Gated DeltaProduct (GDP) recurrence
layers, sparse MQA attention, MoE FFNs and dense FFNs, all connected through
a 3-stream FP32 wide residual. The checkpoint is MXFP4 (~63.4 GB), vocab
262144, 1M context, multimodal (vision tower out of scope for the text
binding), with a built-in 3-token MTP head.

## Sources

| Tag | Source | Authoritative for |
|---|---|---|
| **[R]** | `mistral/Mistral5-NemoChonk-Preview` @ `16916ca`, `vllm/models/nemotron_shortcut/nvidia/` (`model.py`, `resid_fast.py`, `gdp.py`/`gdp_recur.py`, `moe/`, `sdsa/`) | every equation below; line numbers cited per section |
| **[P]** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` `params.json` (fetched 2026-12-17) | dimensions, layer pattern, subsystem counts |
| **[C]** | checkpoint `subset.safetensors` header census (2026-12-20: 55 GB, all 44 physical layers, 58504 tensors; vision/MTP tensors absent) | tensor names, dtypes, per-family counts (table below) |
| **[W]** | `agents/nemocronk` `docs/WIDE_RESIDUAL.md` | wide-residual equations + layer-5 worked values (re-verified from [C]) |

## Shape

| Quantity | Value |
|---|---|
| hidden H / vocab | 3072 / 262144 |
| sublayers / physical layers | 72 pattern slots in 44 physical layers (grouping rule below): GDP 32, MQA 8, MoE 28, dense FFN 4 |
| residual streams | 3 FP32 streams `[T,3,H]`, all initialized to the embedding |
| RMSNorm eps | 1e-5 everywhere (`params.json` `norm_eps`) |
| GDP | 24 qk heads / 24 v heads, Dk 128, Dv 64, conv kernel 4, 3 Householder updates, softplus decay, Mamba2 output gate |
| MQA | 16 Q heads / 1 KV head, head dim 256, no RoPE; DSA indexer 4 heads dim 128, top-k 2048, FP8 indexer/KV |
| MoE | 512 routed experts top-10 + 1 shared; latent 768 (norm after experts); `NORMALIZED_SIGMOID`, bias, `routed_scale` 3.16; MXFP4 expert weights |
| dense FFN | squared-ReLU, clamp scale 16, hidden 12288 |
| context | 1048576 max positions (binding target far below this first) |

Layer pattern (`hybrid_layer_pattern`, [P]):

```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

Census: `M`×32 (GDP), `*`×8 (MQA), `E`×28 (MoE), `-`×4 (dense FFN). The
binding must parse the pattern from config — Nemotron-family follow-ups
will differ — and reject unknown symbols.

Grouping rule (verified against the checkpoint tensor census [C]): the
pattern is 72 sublayer *slots* in execution order. An `M`/`*` slot opens a
physical layer named by its slot index; a following `E` slot joins that
layer as its MoE FFN sublayer; a `-` slot is a standalone dense-FFN layer
named by its slot index. Hence 44 physical layers (indices 0..71 with gaps
at `E` slots, which own no tensors), each holding an attention sublayer
(GDP/MQA), an FFN sublayer (MoE/dense), or — for the 12 `M` layers not
followed by `E` — attention only. Connections follow the sublayer:
`attention_connection` on M/`*` layers, `ffn_connection` on E/`-` layers.

## Forward, in order

### 1. Embedding and stream init ([R] `model.py:776-777`)

All 3 streams start as the token embedding (`.repeat(1, 3)`); streams stay
FP32 for the whole forward (fused-path contract in `resid_fast.py`).

### 2. Connections ([R] `model.py:261-278,241-244,795-796`; [W] §1)

Every sublayer sits between a read and a write on its own connection
(`attention_connection` for M/`*` sublayers, `ffn_connection` for E/`-`):

```text
factors[k] = sigmoid(read_logit[k])                    # unnormalized, static [3]
branch_in  = RMSNorm(sum_k factors[k] * X[k], eps=1e-5)  # norm AFTER mixing
retention[k] = 1 - 0.1 * sigmoid(-retention_logit[k])  # NOTE the negation
Y[k] = retention[k] * X[k] + 2 * sigmoid(write_logit[k]) * U
```

Readout: sigmoid mix (no inner norm) → final RMSNorm → `lm_head`.
`write_init_scale` 0.01 is init-only and appears nowhere in forward.

**Reuse verdict (checked 2026-12-20, `agents/nemocronk` #78/D-024):**
neither committed ninfer family (`hyper_connection_mix`, `hc_sinkhorn_*`)
implements this — they are dynamic-projection mixers over BF16 streams with
no retention decay and no readout op. The binding needs a new small
connection op (FP32 streams; static-logit read with norm-after-mix; decayed
write; readout), oracle = FP64 spec formulas above.

### 3. GDP block ([R] `gdp_recur.py` docstring; [P] `gdp` section)

Per head: `alpha = exp(-exp(A_log) * softplus(a + dt_bias))`; state
`S = alpha*S`; three sequential Householder defect updates per token
(`kq = k*rsqrt(|k|^2+1e-6)`, `u = S kq`, `S += sigmoid(b)(v-u) kq^T`); output
`S (q * rsqrt(|q|^2+1e-6) * scale)`. State FP32 [Dk=128 × Dv=64] per head.
Short conv (kernel 4) on q/k/v; Mamba2-style output gate with `o_norm`.
The reference rounds the block output to BF16; the SM70 prototype keeps
FP32 (contract difference recorded in `GDP_CONTRACT.md`).

### 4. MQA block ([R] `sdsa/`)

Dense-causal fallback is exact for T ≤ 2048 and is the first binding
target. The sparse path adds a DSA indexer (4 heads, dim 128, top-k 2048)
with FP8 indexer/KV — FP8 tensor paths are stubbed on SM70, so the indexer
needs a SIMT/FP32 route (largest open design item; see
`agents/nemocronk` `docs/MQA_CONTRACT.md`).

### 5. FFN blocks

- **Dense (`-`):** `squared_relu(clamp)` FFN, hidden 12288, clamp scale 16.
- **MoE (`E`):** router scores from the **pre-mixer snapshot** (block-entry
  read, before the attention-side write — `shortcut_moe_pos1`); experts run
  on the latent projection `routed_expert_down_proj` [H→768], output RMSNorm
  after experts, then `routed_expert_up_proj`; plus the shared expert on the
  normed read. Routing: `sigmoid(unbiased)` renormalized over top-10,
  ×3.16, selection by biased score (`router_biases` F32 [512]). Expert
  weights are MXFP4 (packed codes + UE8M0 scales), kept 4-bit in the
  `.ninfer` artifact.

## Checkpoint tensor map ([C], subset census 2026-12-20)

Subset holds all 44 physical layers (58,504 tensors: BF16 1028, F32 132,
U8 57344). Counts below are full-model counts (GDP 32 / MQA 8 / MoE 28 /
dense 4 sublayers):

| Family | Per kind | Contents |
|---|---|---|
| global | 1 | `tok_embeddings.weight`, `norm.weight`, `output.weight`, `wide_residual_readout.read_logit` |
| GDP attention | 32 | `wq/wk/wv` (+`o_norm`), `q/k/v_conv1d`, `w_beta`, `w_decay`, `wo_gate`, `decay.{A_log,dt_bias}`, `wo` |
| MQA attention | 8 | `wq/wk/wv/wo` (+`qscale_weight`), `indexer.{wq_b,wk,weights_proj,k_norm,q_input_norm}` |
| connections | 40 attn + 32 ffn | `{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` [3] each |
| norms | 40 + 32 | `attention_norm.weight`, `ffn_norm.weight` |
| MoE | 28 | `gate.weight`, `router_biases` (F32), `routed_expert_{down_proj,up_proj,norm}`, `shared_experts.w{1,2}`, `shortcut_moe_{pre_norm,reader.read_logit}`, `experts.{0..511}.{w1,w2}{,_scale}` (U8 codes) |
| dense FFN | 4 | `ffn.ffn.{w1,w2}{,qscale_weight}` |

The converter slice must re-census the full checkpoint and record
per-tensor checksums in the conversion report (P1 acceptance).

## Reuse map (what exists, what is missing)

| Need | Existing | Gap |
|---|---|---|
| GDP decode/prefill | GDN family + GDP generalization WIP (`nemochonk-wip` branch) | Dv=64 + 3× Householder generalization; sm_70 routes |
| Connection | — (checked: neither HC family fits, D-024) | new FP32 static-logit connection op |
| MoE route (512/top-10) | `moe_topk` WIP | geometry/contract check; latent-768 path |
| MXFP4 experts | NVFP4 only | MXFP4 bank on the `moe_situ` family (D-018) or DP4A GEMV; sm_70 |
| MQA/DSA | dense attention ops | indexer selection without FP8 on sm_70 |
| squared-ReLU dense/shared | linear/swiglu variants | squared-ReLU + clamp 16 variant |

## V100 (sm_70) plan and memory

Follow `docs/maintainer/volta-port.md` (plain-CUDA routes, 96 KiB shared
cap, streaming GEMV; no cp.async/TMA/`mma`). The 63.4 GB checkpoint does
not fit one 32 GB V100: residency strategy (offload tier or 2-GPU pipeline)
is an explicit owner decision before P1 converter acceptance can promise
single-card loads. MXFP4 experts stay 4-bit in the artifact as stored.

## MXFP4 artifact format (frozen 2026-12-20)

Native checkpoint MXFP4, bytes verbatim: E2M1 codes, one UE8M0 scale byte
per 32 K (scale = 2^(byte-127), every byte value valid), low-nibble-first
packing. Registration (S1): format name `mxfp4`, layout `mxfp4_planes_v1`,
C++ `QType::MXFP4` / `QuantLayout::Mxfp4Planes`. One logical matrix tensor
per expert matrix per layer (w1 `[E*I, latent]`, w2 `[E*latent, I]`): payload =
code plane, zero pad to 256-byte alignment, then the natural (unswizzled)
scale plane. No divisor, no 128-row tile constraint, no scale-value
validation. This is the planes-in-one-tensor emission shape (NVFP4
precedent), semantically identical to contiguous per-layer banks.
Scale addressing in C++ is x1 per group (1-byte scales); the generic
x2 fallthrough used by FP16-scale layouts must not apply.

## Structural conversion census (S4, 2026-12-20)

Real-subset conversion executed host-CPU (`--device cpu`, recipe
`nemochonk_direct`, default 32 GB file sharding, 920.3 s) from
`/srv/nvme-data/nemochonk-partial/subset.safetensors` (58,504 tensors) to a
57,912,083,712-byte payload in 2 files (1,112 objects). Structural
acceptance only; no correctness-vs-reference claim (#68 owner call pending).
The bulk artifact was deleted after readback; the S4 report holds the
numbers.

Source-config census: no `config.json`/`params.json` sits beside the subset
(only `manifest.json` + `subset.safetensors`); the real nested
`mistralai/NemoChonk-Nano-95B-A7B-Preview` `params.json` (fetched
2026-12-20) was first translated in scratch to the converter's flat schema
for S4 — 19 mechanical leaf aliases, 0 guessed fields. Since S6 the
converter reads that nested schema natively (`_flatten_nested_params` in
`tools/convert/nemochonk.py`, `params.json` discovery fallback in
`SafetensorsSource`; `config.json` wins when both exist, both-schema dicts
refuse). Every translated value is confirmed or refused by the converter's
eager shape/dtype validation over all 58,504 header entries. Ambiguity
guards: `gdp.n_qk_heads == gdp.n_v_heads` (single `gdp_heads`), and
top-level `hidden_dim` (12288) is the dense-FFN hidden width, not `dim`
(3072); top-level `norm_eps` feeds the `rms_norm_eps` alias — `dsa.norm_eps`
is never read.

Parameter binding (S7a, `src/models/nemochonk/model.h`/`load.cpp`):
`expected_parameters(Config)` is the C++ census mirroring the converter's
`_expected` allowlist (direct tensors, both stacked MXFP4 banks per MoE
layer; `qscale_weight` mates excluded), and `bind_parameters(Binder, Config)`
binds every entry (MXFP4 banks and FP32 router biases by exact format) into
structured per-layer `ParameterReference`s. Structural only: nothing is
materialized, there is no Engine arm or forward path yet, and the GDP
householder multiple is recorded as censused shape with its axis
UNVERIFIED. The host test pins the census against the converter's own
`Model.parameters` over the toy checkpoint (95 parameters, 4 banks) and the
Binder refusals (shape mismatch, missing binding).

| Family | Source | Emitted | Dropped | Refused |
|---|---|---|---|---|
| direct BF16 | 1028 | 1028 | 0 | 0 |
| direct F32 (`router_biases`) | 28 | 28 | 0 | 0 |
| `qscale_weight` F32 | 104 | 0 | 104 | 0 |
| routed-expert U8 (`experts.*`) | 57344 | 56 banks (28 layers x w1/w2) | 0 | 0 |
| vision / MTP | 0 (absent in subset) | — | — | — |

Accounting: 1056 + 104 + 57344 = 58,504. Per-tensor SHA-256 of all 1,056
direct tensors (9,996,280,254 bytes): byte-identical source vs artifact.
MoE planes: streaming SHA-256 of artifact code/scale planes vs concatenated
checkpoint bytes in expert order — 56/56 banks identical, 47,915,728,896
bytes compared (code 45,097,156,608 + scale 2,818,572,288; inter-plane gaps
zero). Full-checkpoint census (vision/MTP tensors) remains owed; subset
structural acceptance is the S4 deliverable.

## Open decisions blocking acceptance

- **Correctness criteria vs the reference** (the reference quantizes
  activations FP4/FP8; the prototype does not): owner decision pending
  (`agents/nemocronk` #68). Until fixed, P1 acceptance is structural
  (pattern/config/conversion/load) only.
- Connection op sequencing (recommend: small dedicated op before/alongside
  GDP work, D-024). MQA FP8-free indexer route. Residency/GPU-count.
