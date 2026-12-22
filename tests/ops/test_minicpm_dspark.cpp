#include "ninfer/ops/minicpm_dspark.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

using Bits = std::uint16_t;

template <class T>
DeviceBuffer upload_values(const std::vector<T>& data) {
    DeviceBuffer result(data.size() * sizeof(T));
    result.copy_from_host(data.data(), result.bytes);
    return result;
}

int check_chain(int vocab, int valid, int k, int batch) {
    constexpr int rank = 256;
    std::vector<Bits> a(vocab * rank), b(a.size()), logits(vocab * k * batch);
    std::vector<int> anchors(batch), expected(batch * k);
    // Small dyadic products sum exactly in FP32. Even ties have an exact ID oracle.
    std::uint32_t seed = 449;
    const auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return f32_to_bf16((int(seed >> 28) - 8) / 16.f);
    };
    for (auto& v : a) v = next();
    for (auto& v : b) v = next();
    for (auto& v : logits) v = next();
    for (int r = 0; r < rank; ++r) a[r] = 0;
    for (int lane = 0; lane < batch; ++lane) {
        int prev = anchors[lane] = lane ? valid - lane : 0;
        for (int step = 0; step < k; ++step) {
            const int col = lane * k + step;
            if (!col) {
                logits[1] = logits[valid - 1] = f32_to_bf16(8.f);
            }
            if (valid < vocab) logits[col * vocab + valid] = f32_to_bf16(1024.f);
            double best = -std::numeric_limits<double>::infinity();
            int id = -1;
            for (int row = 0; row < valid; ++row) {
                double value = bf16_to_f32(logits[col * vocab + row]);
                for (int r = 0; r < rank; ++r) {
                    value += double(bf16_to_f32(a[prev * rank + r])) * bf16_to_f32(b[row * rank + r]);
                }
                if (value > best) {
                    best = value;
                    id = row;
                }
            }
            expected[col] = prev = id;
        }
    }
    auto da = upload_values(a), db = upload_values(b), dl = upload_values(logits);
    auto initial = upload_values(anchors);
    GuardedDeviceBuffer result(batch * k * sizeof(int));
    Tensor w1(da.p, DType::BF16, {rank, vocab}), w2(db.p, DType::BF16, {rank, vocab});
    Tensor base(dl.p, DType::BF16, {vocab, batch * k}), start(initial.p, DType::I32, {batch});
    Tensor out(result.data(), DType::I32, {k, batch});
    WorkspaceArena work(ops::minicpm_dspark_workspace_bytes(vocab, batch));
    try {
        ops::minicpm_dspark_argmax(base, start, w1, w2, vocab + 1, out, work, nullptr);
        return 1;
    } catch (const std::invalid_argument&) {}
    ops::minicpm_dspark_argmax(base, start, w1, w2, valid, out, work, nullptr);
    cuda_synchronize();
    return verify_exact("Markov chain", from_device<int>(result.data(), expected.size()), expected) +
           result.verify_guards("Markov chain output");
}

int check_masks(int width) {
    constexpr int h = 2048;
    std::vector<Bits> mask(h * 6), expected(h * width * 2);
    for (int i = 0; i < h * 6; ++i) mask[i] = static_cast<Bits>(i + 1);
    for (int i = 0; i < h * width * 2; ++i) expected[i] = static_cast<Bits>(i + 12000);
    auto m = upload_values(mask), e = upload_values(expected);
    for (int col = 0; col < width * 2; ++col) {
        if (col % width == 0) continue;
        for (int i = 0; i < h; ++i) expected[h * col + i] = mask[h * (col % width - 1) + i];
    }
    Tensor masks(m.p, DType::BF16, {h, 6}), embeddings(e.p, DType::BF16, {h, width * 2});
    ops::minicpm_dspark_mask(masks, width, embeddings, nullptr);
    cuda_synchronize();
    return verify_exact("mask slots", from_device<Bits>(e.p, expected.size()), expected);
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int failures = check_chain(130560, 130560, 3, 1);
    failures += check_chain(523, 517, 7, 8);
    failures += check_chain(19, 17, 1, 2);
    for (int width : {1, 2, 3, 7}) failures += check_masks(width);
    std::cout << (failures ? "FAIL" : "OK") << " MiniCPM DSpark\n";
    return failures ? 1 : 0;
}
