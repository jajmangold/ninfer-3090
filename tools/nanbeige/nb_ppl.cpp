#include <algorithm>
#include "artifact/reader.h"
#include "core/device.h"
#include "models/nanbeige/execution/forward.h"
#include "models/nanbeige/model.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
using namespace ninfer;
using namespace ninfer::models::nanbeige;
int main(int argc, char** argv) {
    // argv: artifact idsfile
    std::vector<std::int32_t> prompt; { FILE* f=fopen(argv[2],"r"); int x; while(fscanf(f,"%d",&x)==1) prompt.push_back(x); fclose(f);} const int N=(int)prompt.size(), chunk=getenv("NB_CH")?atoi(getenv("NB_CH")):256;
    DeviceContext device(0);
    auto reader = std::make_unique<artifact::Reader>(argv[1]);
    auto plan = plan_load(*reader, false);
    auto model = materialize_model(std::move(plan), device, nullptr);
    device.synchronize();
    ForwardOptions fo; fo.limits = {.max_context = (std::uint32_t)(N + 64), .max_chunk = (std::uint32_t)chunk, .max_sequences = 1};
    if (getenv("NB_KVINT8")) fo.kv_storage = KvCacheStorage::Int8Group64;
    if (getenv("NB_KVINT4")) fo.kv_storage = KvCacheStorage::Int4Group32;
    Forward fwd(*model, fo, device.stream);
    double sum = 0; long cnt = 0; std::vector<float> h;
    for (int at = 0; at + 1 < N; at += chunk) {
        const int w = std::min(chunk, N - 1 - at);   // positions at..at+w-1 predict tokens at+1..at+w
        const Tensor& all = fwd.run_all_logits(std::span<const std::int32_t>(prompt.data() + at, w), at);
        cudaStreamSynchronize(device.stream);
        const std::size_t V = all.ne[0];
        h.resize(V * w);
        cudaMemcpy(h.data(), all.data, V * w * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < w; ++t) {
            const float* r = h.data() + V * t; double mx = r[0]; for (size_t i = 1; i < V; ++i) mx = std::max<double>(mx, r[i]);
            double se = 0; for (size_t i = 0; i < V; ++i) se += std::exp(r[i] - mx);
            const int tgt = prompt[at + t + 1];
            sum += (r[tgt] - mx) - std::log(se); ++cnt;
        }
    }
    std::printf("n=%ld mean_logp=%.5f ppl=%.4f\n", cnt, sum / cnt, std::exp(-sum / cnt));
}
