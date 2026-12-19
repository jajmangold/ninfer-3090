"""The Nanbeige GGUF recipe restores llama.cpp's interleaved Q/K row order to Hugging Face order."""

import torch

from tools.convert.nanbeige import rope_row_order


def _llama_cpp_permute(weights: torch.Tensor, heads: int) -> torch.Tensor:
    # llama.cpp convert_hf_to_gguf.LlamaModel.permute: HF half-split rows -> interleaved pairs.
    rows = weights.shape[0]
    return weights.reshape(heads, 2, rows // heads // 2, *weights.shape[1:]).swapaxes(1, 2).reshape(weights.shape)


def test_rope_row_order_inverts_llama_cpp_permute():
    heads, head_dim, cols = 3, 16, 5
    hf = torch.arange(heads * head_dim * cols, dtype=torch.float32).reshape(heads * head_dim, cols)
    gguf = _llama_cpp_permute(hf, heads)
    assert not torch.equal(gguf, hf)
    restored = gguf[rope_row_order(heads, head_dim)]
    assert torch.equal(restored, hf)


def test_rope_row_order_is_a_permutation_within_heads():
    order = rope_row_order(4, 128)
    assert sorted(order) == list(range(4 * 128))
    assert order[:3] == [0, 2, 4] and order[64:67] == [1, 3, 5]
