#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace ninfer::ops {

// Transient capacity for chained argmax with physical vocabulary V and B sequences.
[[nodiscard]] std::size_t minicpm_dspark_workspace_bytes(int vocab, int batch);

// Contiguous tensors, independent batches, 1 <= B <= 8, 1 <= K <= 7, 1 <= V <= 130560.
// BF16 logits [V,K*B], BF16 16-byte aligned w1,w2 [256,V], I32 anchors [B] in [0,V).
// Start prev = anchors[b]. For each i from 0 through K-1, write to I32 drafts[i,b]
// the lowest v in [0,public_vocab) maximizing
//   logits[v,b*K+i] + sum_r w1[r,prev] * w2[r,v]
// and use it for the next prev. Require finite scores and 1 <= public_vocab <= V.
// Only drafts [K,B] and caller-provided scratch are written. Neither may alias inputs.
void minicpm_dspark_argmax(const Tensor& logits, const Tensor& anchors, const Tensor& w1,
                           const Tensor& w2, int public_vocab, Tensor& drafts,
                           WorkspaceArena& work, cudaStream_t stream);

// In-place on contiguous BF16 embeddings [2048,width*B], 1 <= width <= 7, 1 <= B <= 8.
// Preserve each anchor column b*width, copy column i-1 of the disjoint contiguous
// BF16 mask [2048,6] into column b*width+i for 1 <= i < width. No scratch.
void minicpm_dspark_mask(const Tensor& mask, int width, Tensor& embeddings, cudaStream_t stream);

} // namespace ninfer::ops
