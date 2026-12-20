// moe_situ_mxfp4_perf_check.cu — #77 S4 paired-perf harness: the fork's MXFP4 relu2 experts
// (moe_situ_experts, SituExpertBank MXFP4 planes) at NemoChonk geometry (E=512, latent H=768,
// I=4096, T=1, k=10 distinct random experts per call), mirroring chonk's moe_relu2_perf_check.cu
// method exactly: 20 rotating L2-cold id sets (mt19937(7), shuffle-take-10), 40 warm-up calls,
// median of 7 batches of 20 calls. Every batch value is printed with the median/min/max —
// a lone median hides outliers (chonk D-020's 311 us batch). Not in ctest (needs an idle GPU,
// ~3.4 GB of banks); pin the card by UUID, never index, and run same-session against chonk's
// moe_relu2_perf_check for the paired bars: (a) fork <= 0.5 x serial DP4A, (b) fork within
// 10% of chonk's fused moe_relu2_experts. T=16 is report-only (no bar fixed there).
// Weight bytes per call for GB/s: 10 experts x 2 matrices x (I*H/2 codes + I*H/32 scales).
#include "ninfer/ops/moe_situ.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include <cuda_runtime.h>

namespace {

__global__ void fill_bytes(uint8_t* p, size_t n, unsigned salt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (uint8_t)(((i + salt) * 2654435761u) >> 24);
}
__global__ void fill_scales(uint8_t* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (uint8_t)(120 + (i * 2654435761u >> 28) % 6);
}
__global__ void fill_x(float* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = ((int)((i * 2654435761u) >> 20) % 2001 - 1000) * 1e-3f;
}

struct Timing {
    double median = 0, mn = 0, mx = 0;
    std::vector<double> batches; // per-call us of each of the 7 batches
};

template <typename F>
Timing measure_us(F&& fn) {
    for (int i = 0; i < 40; ++i) fn(i);
    cudaDeviceSynchronize();
    Timing t;
    for (int r = 0; r < 7; ++r) {
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int i = 0; i < 20; ++i) fn(i);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        t.batches.push_back(ms * 1000.0 / 20);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    std::vector<double> sorted = t.batches;
    std::sort(sorted.begin(), sorted.end());
    t.median = sorted[3];
    t.mn = sorted.front();
    t.mx = sorted.back();
    return t;
}

void print_timing(const char* label, const Timing& t, double bytes) {
    std::printf("%s: median %.1f us (min %.1f, max %.1f)  weight bandwidth %.0f GB/s\n", label, t.median, t.mn, t.mx,
                bytes / (t.median * 1e-6) / 1e9);
    std::printf("  batches (us/call):");
    for (const double v : t.batches) { std::printf(" %.1f", v); }
    std::printf("\n");
}

} // namespace

int main() {
    const int E = 512, H = 768, I = 4096, k = 10, SETS = 20;
    {
        cudaDeviceProp prop{};
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            std::printf("device: %s (visible index %d)\n", prop.name, dev);
        }
    }
    uint8_t *w1, *w1s, *w2, *w2s;
    cudaMalloc(&w1, (size_t)E * I * H / 2);
    cudaMalloc(&w1s, (size_t)E * I * H / 32);
    cudaMalloc(&w2, (size_t)E * H * I / 2);
    cudaMalloc(&w2s, (size_t)E * H * I / 32);
    fill_bytes<<<1024, 256>>>(w1, (size_t)E * I * H / 2, 1);
    fill_bytes<<<1024, 256>>>(w2, (size_t)E * H * I / 2, 2);
    fill_scales<<<1024, 256>>>(w1s, (size_t)E * I * H / 32);
    fill_scales<<<1024, 256>>>(w2s, (size_t)E * H * I / 32);

    ninfer::ops::SituExpertBank bank;
    bank.format = ninfer::QType::MXFP4;
    bank.mxfp4_w1 = w1;
    bank.mxfp4_w1_scales = w1s;
    bank.mxfp4_w2 = w2;
    bank.mxfp4_w2_scales = w2s;
    bank.experts = E;
    bank.hidden = H;
    bank.intermediate = I;

    // Identical id construction to chonk's harness: mt19937(7), shuffle, take 10, 20 sets.
    std::mt19937 rng(7);
    std::vector<std::vector<int32_t>> sets(SETS);
    int32_t* dids = nullptr;
    cudaMalloc(&dids, (size_t)SETS * k * 4);
    for (int s = 0; s < SETS; ++s) {
        std::vector<int> perm(E);
        for (int i = 0; i < E; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        sets[s].assign(perm.begin(), perm.begin() + k);
        cudaMemcpy(dids + (size_t)s * k, sets[s].data(), k * 4, cudaMemcpyHostToDevice);
    }

    float *z, *wts, *out;
    cudaMalloc(&z, H * 4);
    cudaMalloc(&wts, k * 4);
    cudaMalloc(&out, H * 4);
    fill_x<<<4, 256>>>(z, H);
    std::vector<float> hw(k, 0.1f);
    cudaMemcpy(wts, hw.data(), k * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    const double bytes = (double)k * 2.0 * ((double)I * H / 2 + (double)I * H / 32);
    {
        ninfer::DeviceArena arena(ninfer::ops::moe_situ_experts_workspace_bytes(bank, k) + 4096);
        const ninfer::Tensor tz(z, ninfer::DType::FP32, {H, 1});
        const ninfer::Tensor tw(wts, ninfer::DType::FP32, {k, 1});
        ninfer::Tensor tout(out, ninfer::DType::FP32, {H, 1});
        const Timing t = measure_us([&](int i) {
            const ninfer::Tensor tids(dids + (size_t)(i % SETS) * k, ninfer::DType::I32, {k, 1});
            ninfer::ops::moe_situ_experts(bank, tz, tids, &tw, 4.0F, 25.0F, arena, tout, nullptr);
        });
        print_timing("fork fused T=1 ", t, bytes);
    }

    // T=16, report-only (no bar fixed at T=16; the paired bars are T=1).
    {
        const int T16 = 16;
        float *z16, *wts16, *out16;
        int32_t* ids16;
        cudaMalloc(&z16, (size_t)T16 * H * 4);
        cudaMalloc(&wts16, (size_t)T16 * k * 4);
        cudaMalloc(&out16, (size_t)T16 * H * 4);
        cudaMalloc(&ids16, (size_t)T16 * k * 4);
        fill_x<<<16, 256>>>(z16, (size_t)T16 * H);
        std::vector<float> hw16((size_t)T16 * k, 0.1f);
        cudaMemcpy(wts16, hw16.data(), (size_t)T16 * k * 4, cudaMemcpyHostToDevice);
        std::vector<int32_t> flat((size_t)T16 * k);
        for (int t = 0; t < T16; ++t)
            for (int s = 0; s < k; ++s) flat[(size_t)t * k + s] = sets[t % SETS][s];
        cudaMemcpy(ids16, flat.data(), (size_t)T16 * k * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        ninfer::DeviceArena arena(ninfer::ops::moe_situ_experts_workspace_bytes(bank, (int64_t)T16 * k) + 4096);
        const ninfer::Tensor tz(z16, ninfer::DType::FP32, {H, T16});
        const ninfer::Tensor tids(ids16, ninfer::DType::I32, {k, T16});
        const ninfer::Tensor tw(wts16, ninfer::DType::FP32, {k, T16});
        ninfer::Tensor tout(out16, ninfer::DType::FP32, {H, T16});
        const Timing t = measure_us([&](int) {
            ninfer::ops::moe_situ_experts(bank, tz, tids, &tw, 4.0F, 25.0F, arena, tout, nullptr);
        });
        const double bytes16 = (double)T16 * bytes;
        print_timing("fork fused T=16", t, bytes16);
    }
    return 0;
}

