#pragma once

// Written for NInfer-3090.
//
// Normalised 128-point Walsh-Hadamard rotation of BF16 head vectors, in place. Applied to the query and key
// tensors before attention when the KV cache is Int4Group32: the scores q.k are unchanged by an orthogonal
// rotation of both, and rotated keys quantise to 4 bits with far less error because the transform spreads
// outlier channels. Values are not rotated.

#include <cuda_runtime.h>

#include "core/tensor.h"

namespace ninfer::models::nanbeige {

// x: BF16 [128, n] contiguous (n = heads * tokens).
void hadamard128_bf16_inplace(Tensor& x, cudaStream_t stream);

} // namespace ninfer::models::nanbeige
