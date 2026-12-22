// Implements include/ninfer/ops/minicpm_dspark.h.
#include "ninfer/ops/minicpm_dspark.h"
#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int kWarps = 8;
constexpr int kRank = 256;
constexpr int kHidden = 2048;

struct Winner {
    float score;
    int id;
};

__device__ Winner better(Winner a, Winner b) {
    return b.score > a.score || (a.score == b.score && b.id < a.id) ? b : a;
}

__device__ Winner warp_best(Winner x) {
#pragma unroll
    for (int offset = 16; offset; offset /= 2) {
        x = better(x, {__shfl_down_sync(0xffffffff, x.score, offset),
                       __shfl_down_sync(0xffffffff, x.id, offset)});
    }
    return x;
}

// One warp streams one aligned row of W2. Store one winner per eight rows.
__global__ void rank_rows(const __nv_bfloat16* logits, const int* anchors,
                          const uint4* w1, const uint4* w2, int vocab, int count,
                          int k, int i, const int* drafts, Winner* partial) {
    const int batch = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = kWarps * blockIdx.x + warp;
    __shared__ Winner best[kWarps];
    Winner candidate{-CUDART_INF_F, row};
    if (row < count) {
        const int prev = i ? drafts[batch * k + i - 1] : anchors[batch];
        const int safe = unsigned(prev) < unsigned(vocab) ? prev : 0;
        const uint4 a = w1[safe * 32 + lane];
        const uint4 b = w2[row * 32 + lane];
        const unsigned x[] = {a.x, a.y, a.z, a.w};
        const unsigned y[] = {b.x, b.y, b.z, b.w};
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p = bf16x2_bits_to_float2(x[j]);
            const float2 q = bf16x2_bits_to_float2(y[j]);
            dot = fmaf(p.y, q.y, fmaf(p.x, q.x, dot));
        }
        dot = warp_reduce_sum(dot);
        if (!lane) candidate.score = __bfloat162float(logits[(batch * k + i) * vocab + row]) + dot;
    }
    if (!lane) best[warp] = candidate;
    __syncthreads();
    if (warp == 0) {
        const auto result = warp_best(lane < kWarps ? best[lane] : Winner{-CUDART_INF_F, count});
        if (!lane) partial[batch * gridDim.x + blockIdx.x] = result;
    }
}

__global__ void select_token(const Winner* partial, int tiles, int k, int i, int* drafts) {
    __shared__ Winner best[kWarps];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    Winner x{-CUDART_INF_F, 0};
    for (int j = threadIdx.x; j < tiles; j += kWarps * 32) {
        x = better(x, partial[blockIdx.x * tiles + j]);
    }
    x = warp_best(x);
    if (!lane) best[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = warp_best(lane < kWarps ? best[lane] : Winner{-CUDART_INF_F, 0});
        if (!lane) drafts[blockIdx.x * k + i] = x.id;
    }
}

__global__ void replace_masks(const unsigned short* mask, unsigned short* output, int width) {
    const int slot = blockIdx.x + 1;
    for (int j = threadIdx.x; j < kHidden; j += blockDim.x) {
        output[(blockIdx.y * width + slot) * kHidden + j] = mask[(slot - 1) * kHidden + j];
    }
}

bool shape(const Tensor& t, DType type, int rows, int cols) {
    return t.data && t.dtype == type && t.ne[0] == rows && t.ne[1] == cols &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous();
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data);
    const auto y = reinterpret_cast<std::uintptr_t>(b.data);
    return x < y ? y - x < a.bytes() : x - y < b.bytes();
}
} // namespace

std::size_t minicpm_dspark_workspace_bytes(int vocab, int batch) {
    if (vocab <= 0 || vocab > 130560 || batch <= 0 || batch > 8)
        throw std::invalid_argument("minicpm_dspark: invalid vocabulary or batch");
    return sizeof(Winner) * ((vocab + kWarps - 1) / kWarps) * batch;
}

void minicpm_dspark_argmax(const Tensor& logits, const Tensor& anchors, const Tensor& w1,
                           const Tensor& w2, int public_vocab, Tensor& drafts,
                           WorkspaceArena& work, cudaStream_t stream) {
    const int vocab = logits.ne[0], batch = drafts.ne[1], k = drafts.ne[0];
    const auto bytes = minicpm_dspark_workspace_bytes(vocab, batch);
    if (k < 1 || k > 7 || public_vocab < 1 || public_vocab > vocab ||
        !shape(logits, DType::BF16, vocab, batch * k) || !shape(anchors, DType::I32, batch, 1) ||
        !shape(drafts, DType::I32, k, batch) || !shape(w1, DType::BF16, kRank, vocab) ||
        !shape(w2, DType::BF16, kRank, vocab) || reinterpret_cast<std::uintptr_t>(w1.data) % 16 ||
        reinterpret_cast<std::uintptr_t>(w2.data) % 16 || overlaps(drafts, logits) ||
        overlaps(drafts, anchors) || overlaps(drafts, w1) || overlaps(drafts, w2))
        throw std::invalid_argument("minicpm_dspark_argmax: incompatible tensors");
    auto scope = work.scope();
    auto* partial = static_cast<Winner*>(work.alloc_bytes(bytes).data);
    const int tiles = (public_vocab + kWarps - 1) / kWarps;
    for (int i = 0; i < k; ++i) {
        rank_rows<<<dim3(tiles, batch), 32 * kWarps, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<const int*>(anchors.data),
            static_cast<const uint4*>(w1.data), static_cast<const uint4*>(w2.data),
            vocab, public_vocab, k, i, static_cast<const int*>(drafts.data), partial);
        CUDA_CHECK(cudaGetLastError());
        select_token<<<batch, 32 * kWarps, 0, stream>>>(partial, tiles, k, i, static_cast<int*>(drafts.data));
        CUDA_CHECK(cudaGetLastError());
    }
}

void minicpm_dspark_mask(const Tensor& mask, int width, Tensor& embeddings, cudaStream_t stream) {
    if (width < 1 || width > 7 || embeddings.ne[1] < width || embeddings.ne[1] % width ||
        embeddings.ne[1] / width > 8 || !shape(embeddings, DType::BF16, kHidden, embeddings.ne[1]) ||
        !shape(mask, DType::BF16, kHidden, 6) || overlaps(mask, embeddings))
        throw std::invalid_argument("minicpm_dspark_mask: incompatible tensors");
    if (width == 1) return;
    replace_masks<<<dim3(width - 1, embeddings.ne[1] / width), 256, 0, stream>>>(
        static_cast<const unsigned short*>(mask.data), static_cast<unsigned short*>(embeddings.data), width);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
