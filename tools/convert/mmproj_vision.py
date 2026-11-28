"""The vision tower from a llama.cpp `mmproj` GGUF (architecture `clip`, projector `qwen3vl_merger`).

Ternary Bonsai 2.5 ships Qwen3.8-27B's vision tower as `...-mmproj-BF16.gguf`. `qwen3_5.build_model`
names every vision parameter's source after the HF checkpoint (`model.visual.*`); `MmprojSource`
serves those names from the GGUF (BF16/F32 words, read exactly), and `assign_vision` gives every
vision parameter that source in the official Qwen3.8-27B vision formats (the ones `_optional` picks:
Q6 patch embedding, Q8 merger, Q4 attention query/key/value and fc1, Q5 the rest) or its direct format.

The name map follows ninfer-all's `qwen35_vision_name_map` (tools/convert/sources/gguf_source.py,
checked there against a real checkpoint/mmproj pair): LayerNorms are not shifted, `merger.norm` is
`v.post_ln`, and the Conv3d patch kernel (temporal depth 2) is stored as two 2D kernels
`v.patch_embd.weight` and `.weight.1`, stacked back on axis 2 here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .methods import cast_direct, grouped_absmax
from .official_recipes import Q4, Q5, Q6, Q8
from .sources.gguf_ternary import GGUFFile

HF = "model.visual."


@dataclass(frozen=True, slots=True)
class _Info:
    shape: tuple[int, ...]
    dtype: str


def vision_name_map(depth: int) -> dict[str, str]:
    names = {
        HF + "patch_embed.proj.bias": "v.patch_embd.bias",
        HF + "pos_embed.weight": "v.position_embd.weight",
        HF + "merger.norm.weight": "v.post_ln.weight",
        HF + "merger.norm.bias": "v.post_ln.bias",
        HF + "merger.linear_fc1.weight": "mm.0.weight",
        HF + "merger.linear_fc1.bias": "mm.0.bias",
        HF + "merger.linear_fc2.weight": "mm.2.weight",
        HF + "merger.linear_fc2.bias": "mm.2.bias",
    }
    for i in range(depth):
        b, v = f"{HF}blocks.{i}.", f"v.blk.{i}."
        for hf, gg in (
            ("norm1", "ln1"),
            ("norm2", "ln2"),
            ("attn.qkv", "attn_qkv"),
            ("attn.proj", "attn_out"),
            ("mlp.linear_fc1", "ffn_up"),
            ("mlp.linear_fc2", "ffn_down"),
        ):
            for kind in ("weight", "bias"):
                names[f"{b}{hf}.{kind}"] = f"{v}{gg}.{kind}"
    return names


class MmprojSource:
    """has()/describe()/read_flat() over an mmproj GGUF under the HF vision names."""

    PATCH = HF + "patch_embed.proj.weight"

    def __init__(self, gguf: GGUFFile, config: dict) -> None:
        if gguf.kv.get("general.architecture") != "clip" or gguf.kv.get(
            "clip.projector_type"
        ) != "qwen3vl_merger":
            raise ValueError(f"{gguf.path}: not a qwen3vl_merger mmproj GGUF")
        expected = {
            "clip.vision.block_count": config["depth"],
            "clip.vision.embedding_length": config["hidden_size"],
            "clip.vision.feed_forward_length": config["intermediate_size"],
            "clip.vision.attention.head_count": config["num_heads"],
            "clip.vision.patch_size": config["patch_size"],
            "clip.vision.spatial_merge_size": config["spatial_merge_size"],
        }
        for key, value in expected.items():
            if gguf.kv.get(key) != value:
                raise ValueError(f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {value!r}")
        if any(gguf.kv.get("clip.vision.is_deepstack_layers", ())):
            raise ValueError(f"{gguf.path}: deepstack layers are not supported")
        if config["temporal_patch_size"] != 2:
            raise ValueError("only temporal_patch_size 2 (two stored kernel slices) is supported")
        self.gguf = gguf
        self.path = gguf.path
        self.config: dict = {}
        self.names = vision_name_map(config["depth"])
        mapped = set(self.names.values()) | {"v.patch_embd.weight", "v.patch_embd.weight.1"}
        if mapped != set(gguf.tensors):
            raise ValueError(
                f"{gguf.path}: tensor set differs (missing {sorted(mapped - set(gguf.tensors))[:5]}, "
                f"extra {sorted(set(gguf.tensors) - mapped)[:5]})"
            )
        h, p = config["hidden_size"], config["patch_size"]
        self._patch_shape = (h, config.get("in_channels", 3), 2, p, p)
        self._cache: tuple[str, torch.Tensor] | None = None

    def has(self, name: str) -> bool:
        return name == self.PATCH or name in self.names

    def describe(self, name: str) -> _Info:
        if name == self.PATCH:
            return _Info(self._patch_shape, "F32")
        info = self.gguf.info(self.names[name])
        return _Info(tuple(info.shape), info.type_name)

    def _values(self, name: str) -> torch.Tensor:
        if self._cache is not None and self._cache[0] == name:
            return self._cache[1]
        if name == self.PATCH:
            o, c, _, ph, pw = self._patch_shape
            slices = [
                self.gguf.read_direct(t).reshape(o, c, ph, pw)
                for t in ("v.patch_embd.weight", "v.patch_embd.weight.1")
            ]
            values = np.stack(slices, axis=2)
        else:
            values = self.gguf.read_direct(self.names[name])
        flat = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))
        self._cache = (name, flat)
        return flat

    def read_flat(self, name: str, begin: int = 0, end: int | None = None) -> torch.Tensor:
        values = self._values(name)
        end = values.numel() if end is None else end
        if not 0 <= begin <= end <= values.numel():
            raise ValueError(f"{name}: element range [{begin},{end}) exceeds {values.numel()}")
        return values[begin:end].clone()


def vision_format(name: str) -> str:
    if name == "vision/patch_embedding":
        return Q6
    if name.startswith("vision/merger/"):
        return Q8
    if name.endswith(("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")):
        return Q4
    return Q5


def assign_vision(model, recipe, gguf: GGUFFile) -> None:
    """Every vision parameter from the mmproj: projections quantised in the official formats,
    everything else cast to its direct format."""

    source = MmprojSource(gguf, model.components["vision"]["config"])
    if gguf.kv.get("clip.vision.projection_dim") != model.config["hidden_size"]:
        raise ValueError(f"{gguf.path}: the merger does not project to the text hidden size")
    for name, parameter in model.parameters.items():
        if not name.startswith("vision/"):
            continue
        logical = model.source(name, source)
        if parameter.projection:
            recipe.assign(name, format=vision_format(name), method=grouped_absmax, source=logical)
        else:
            recipe.assign(name, format=parameter.direct_format, method=cast_direct, source=logical)
