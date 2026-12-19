// NEMO-002: Gated DeltaProduct oracle fixtures (host-only, no GPU, no gtest).
//
// Always runs: hand-computed micro-goldens (cases A/B/C below) plus property
// checks (split-continuity, zero/beta-zero identities, determinism, gate math).
// Optionally (argv[1] = vectors file from gen_gdp_vectors.py): cross-checks
// this oracle against flash-linear-attention's naive reference in fp32.
//
// NEMO-002: host-only GDP oracle fixtures (no GPU, no gtest).
// Layouts: q (T,Hqk,Dk), k (T*nh,Hqk,Dk), v (T*nh,Hv,Dv), beta (T*nh,Hv),
// g (T,Hv) or empty, state (Hv,Dk,Dv); row-major, head outermost as in gdn_ref.h.
// Builds alone:
//   g++ -std=c++17 -I src tests/ops/test_gated_delta_product.cpp -o t && ./t
//   (add the checked-in vectors path as argv[1] for the FLA cross-check).

#include "ops/gdp_ref.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using ninfer::test::gdp_ref::Inputs;
using ninfer::test::gdp_ref::Result;

int g_failures = 0;

void check_vec(const char* name, const std::vector<double>& got, const std::vector<double>& want,
               double rel, double abs_tol) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: size %zu vs %zu\n", name, got.size(), want.size());
        ++g_failures;
        return;
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(got[i] - want[i]);
        const double tol = abs_tol + rel * std::fabs(want[i]);
        if (err > tol) {
            std::printf("FAIL %s[%zu]: got %.12g want %.12g err %.3g tol %.3g\n", name, i,
                        got[i], want[i], err, tol);
            ++g_failures;
            return;
        }
        worst = std::max(worst, err);
    }
    std::printf("ok %s (n=%zu worst_abs_err=%.3g)\n", name, got.size(), worst);
}

// Case A: Dk=2 Dv=2 H=1 T=1 nh=1, no decay, no norm, scale=1, state=0.
// q=[1,0] k=[1,1] v=[3,5] beta=0.5 -> out=[1.5,2.5], state=[[1.5,1.5],[2.5,2.5]].
Inputs case_a() {
    Inputs in;
    in.dk_head_dim = 2;
    in.dv_head_dim = 2;
    in.qk_heads = 1;
    in.value_heads = 1;
    in.tokens = 1;
    in.num_householder = 1;
    in.q = {1.f, 0.f};
    in.k = {1.f, 1.f};
    in.v = {3.f, 5.f};
    in.beta = {0.5f};
    in.state = {0.f, 0.f, 0.f, 0.f};
    return in;
}

void test_case_a() {
    const Result r = evaluate(case_a(), 1.0, false);
    check_vec("A.out", r.out, {1.5, 2.5}, 0.0, 1e-12);
    check_vec("A.state", r.final_state, {1.5, 1.5, 2.5, 2.5}, 0.0, 1e-12);
}

// Case B: as A but g=ln(0.5), identity initial state.
// out=[1.75,2.25], state=[[1.75,1.25],[2.25,2.75]].
void test_case_b() {
    Inputs in = case_a();
    in.g = {static_cast<float>(std::log(0.5))};
    in.state = {1.f, 0.f, 0.f, 1.f};
    const Result r = evaluate(in, 1.0, false);
    check_vec("B.out", r.out, {1.75, 2.25}, 0.0, 1e-9);
    check_vec("B.state", r.final_state, {1.75, 1.25, 2.25, 2.75}, 0.0, 1e-9);
}

// Case C: as A (state carried) plus second householder k2=[0,1] v2=[1,1] beta2=1.
// out=[1.5,2.5] (q reads column 0 only), state=[[1.5,1.0],[2.5,1.0]].
void test_case_c() {
    Inputs in = case_a();
    in.num_householder = 2;
    in.k = {1.f, 1.f, 0.f, 1.f};
    in.v = {3.f, 5.f, 1.f, 1.f};
    in.beta = {0.5f, 1.f};
    const Result r = evaluate(in, 1.0, false);
    check_vec("C.out", r.out, {1.5, 2.5}, 0.0, 1e-12);
    check_vec("C.state", r.final_state, {1.5, 1.0, 2.5, 1.0}, 0.0, 1e-12);
}

// Split-continuity: evaluate(T) == evaluate first half, then second half from
// the snapshot state. Uses a deterministic PRNG fixture at NemoChonk-ish shape.
Inputs random_fixture(std::uint64_t seed, int dk, int dv, int hqk, int hv, int t, int nh,
                      bool has_g) {
    Inputs in;
    in.dk_head_dim = dk;
    in.dv_head_dim = dv;
    in.qk_heads = hqk;
    in.value_heads = hv;
    in.tokens = t;
    in.num_householder = nh;
    std::mt19937 gen(static_cast<std::uint32_t>(seed));
    std::normal_distribution<float> n(0.f, 0.5f);
    auto fill = [&](std::size_t count) {
        std::vector<float> x(count);
        for (float& e : x) { e = n(gen); }
        return x;
    };
    in.q = fill(static_cast<std::size_t>(t * hqk * dk));
    in.k = fill(static_cast<std::size_t>(t * nh * hqk * dk));
    in.v = fill(static_cast<std::size_t>(t * nh * hv * dv));
    in.beta.resize(static_cast<std::size_t>(t * nh * hv));
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (float& e : in.beta) { e = u(gen); }
    if (has_g) {
        in.g.resize(static_cast<std::size_t>(t * hv));
        std::uniform_real_distribution<float> ug(-2.f, 0.25f);
        for (float& e : in.g) { e = ug(gen); }
    }
    in.state = fill(static_cast<std::size_t>(hv * dk * dv));
    return in;
}

void test_split_continuity() {
    Inputs full = random_fixture(1234, 16, 8, 2, 2, 4, 3, true);
    const double scale = 1.0 / std::sqrt(16.0);
    const Result whole = evaluate(full, scale, true, true);

    Inputs first = full;
    first.tokens = 2;
    first.q.resize(static_cast<std::size_t>(2 * 2 * 16));
    first.k.resize(static_cast<std::size_t>(2 * 3 * 2 * 16));
    first.v.resize(static_cast<std::size_t>(2 * 3 * 2 * 8));
    first.beta.resize(static_cast<std::size_t>(2 * 3 * 2));
    first.g.resize(static_cast<std::size_t>(2 * 2));
    const Result r1 = evaluate(first, scale, true, true);

    Inputs second = full;
    second.tokens = 2;
    second.q.erase(second.q.begin(), second.q.begin() + static_cast<std::ptrdiff_t>(2 * 2 * 16));
    second.k.erase(second.k.begin(), second.k.begin() + static_cast<std::ptrdiff_t>(2 * 3 * 2 * 16));
    second.v.erase(second.v.begin(), second.v.begin() + static_cast<std::ptrdiff_t>(2 * 3 * 2 * 8));
    second.beta.erase(second.beta.begin(), second.beta.begin() + static_cast<std::ptrdiff_t>(2 * 3 * 2));
    second.g.erase(second.g.begin(), second.g.begin() + static_cast<std::ptrdiff_t>(2 * 2));
    second.state = std::vector<float>(r1.final_state.begin(), r1.final_state.end());
    // float round-trip of the carried state, as a real kernel handoff would do.
    for (float& e : second.state) { e = static_cast<float>(static_cast<double>(e)); }
    const Result r2 = evaluate(second, scale, true);

    std::vector<double> tail(whole.out.begin() + static_cast<std::ptrdiff_t>(2 * 2 * 8), whole.out.end());
    // Tolerances cover the float round-trip of the carried state, not oracle error.
    check_vec("split.out_tail", r2.out, tail, 1e-7, 1e-7);
    check_vec("split.state", r2.final_state, whole.final_state, 1e-7, 1e-7);
}

void test_identities() {
    // beta = 0 with no decay: state passes through untouched.
    Inputs in = random_fixture(77, 8, 4, 1, 1, 3, 2, false);
    for (float& e : in.beta) { e = 0.f; }
    const std::vector<float> s0 = in.state;
    const Result r = evaluate(in, 0.25, false);
    std::vector<double> want(s0.begin(), s0.end());
    check_vec("beta0.state", r.final_state, want, 0.0, 1e-12);

    // q = 0: readout is exactly zero regardless of state.
    Inputs zq = random_fixture(78, 8, 4, 1, 1, 3, 2, true);
    for (float& e : zq.q) { e = 0.f; }
    const Result rz = evaluate(zq, 0.25, false);
    check_vec("zeroq.out", rz.out, std::vector<double>(rz.out.size(), 0.0), 0.0, 0.0);

    // Gate math: o *= sigmoid(logit); logit 0 halves the readout.
    Inputs g = case_a();
    g.gate = {0.f, 0.f};
    const Result rg = evaluate(g, 1.0, false);
    check_vec("gate0.out", rg.out, {0.75, 1.25}, 0.0, 1e-12);
}

// Optional FLA cross-check. Format emitted by gen_gdp_vectors.py:
//   GDPVEC1 <ncases>
//   CASE dk dv hqk hv t nh has_g norm scale
//   <count> <floats...>   (repeated: Q K V BETA [G] STATE OUT FSTATE)
void test_vector_file(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::printf("skip vectors: cannot open %s\n", path);
        return;
    }
    std::string magic;
    int ncases = 0;
    f >> magic >> ncases;
    if (magic != "GDPVEC1" || ncases <= 0) {
        std::printf("FAIL vectors: bad header\n");
        ++g_failures;
        return;
    }
    for (int c = 0; c < ncases; ++c) {
        std::string tag;
        Inputs in;
        int has_g = 0, norm = 0;
        double scale = 1.0;
        f >> tag >> in.dk_head_dim >> in.dv_head_dim >> in.qk_heads >> in.value_heads >>
            in.tokens >> in.num_householder >> has_g >> norm >> scale;
        if (tag != "CASE" || !f) {
            std::printf("FAIL vectors: bad CASE %d\n", c);
            ++g_failures;
            return;
        }
        auto read = [&](std::size_t n, std::vector<float>& v, const char* what) {
            std::string t;
            std::size_t m = 0;
            f >> t >> m;
            if (t != what || m != n || !f) {
                std::printf("FAIL vectors case %d: bad %s\n", c, what);
                ++g_failures;
                return false;
            }
            v.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                double x = 0;
                f >> x;
                v[i] = static_cast<float>(x);
            }
            return true;
        };
        auto read_d = [&](std::size_t n, std::vector<double>& v, const char* what) {
            std::string t;
            std::size_t m = 0;
            f >> t >> m;
            if (t != what || m != n || !f) {
                std::printf("FAIL vectors case %d: bad %s\n", c, what);
                ++g_failures;
                return false;
            }
            v.resize(n);
            for (std::size_t i = 0; i < n; ++i) { f >> v[i]; }
            return true;
        };
        const std::int64_t Dk = in.dk_head_dim, Dv = in.dv_head_dim, Hqk = in.qk_heads,
                            Hv = in.value_heads, T = in.tokens, Nh = in.num_householder;
        std::vector<float> q, k, v, beta, gv, st;
        std::vector<double> want_out, want_state;
        bool ok = read(static_cast<std::size_t>(T * Hqk * Dk), q, "Q") &&
                  read(static_cast<std::size_t>(T * Nh * Hqk * Dk), k, "K") &&
                  read(static_cast<std::size_t>(T * Nh * Hv * Dv), v, "V") &&
                  read(static_cast<std::size_t>(T * Nh * Hv), beta, "BETA");
        if (has_g) { ok = ok && read(static_cast<std::size_t>(T * Hv), gv, "G"); }
        ok = ok && read(static_cast<std::size_t>(Hv * Dk * Dv), st, "STATE") &&
             read_d(static_cast<std::size_t>(T * Hv * Dv), want_out, "OUT") &&
             read_d(static_cast<std::size_t>(Hv * Dk * Dv), want_state, "FSTATE");
        if (!ok) { return; }
        in.q = q;
        in.k = k;
        in.v = v;
        in.beta = beta;
        in.g = gv;
        in.state = st;
        const Result r = evaluate(in, scale, norm != 0);
        char name[64];
        std::snprintf(name, sizeof(name), "vec%d.out", c);
        // Torch reference computes in fp32; fp64 oracle must land within fp32 noise.
        check_vec(name, r.out, want_out, 5e-5, 1e-6);
        std::snprintf(name, sizeof(name), "vec%d.state", c);
        // States accumulate fp32 rounding over steps; still 10x inside kernel criteria.
        check_vec(name, r.final_state, want_state, 1e-4, 1e-5);
    }
    std::printf("ok vectors file (%d cases)\n", ncases);
}

} // namespace

int main(int argc, char** argv) {
#ifdef NINFER_SOURCE_DIR
    const std::filesystem::path fallback = std::filesystem::path(NINFER_SOURCE_DIR) /
                                           "tests" / "fixtures" / "gated_delta_product" /
                                           "vectors.txt";
#else
    const std::filesystem::path fallback;
#endif
    if (argc > 2 || (argc == 1 && fallback.empty())) {
        std::fprintf(stderr, "usage: %s [vectors.txt]\n", argv[0]);
        return 2;
    }
    test_case_a();
    test_case_b();
    test_case_c();
    test_split_continuity();
    test_identities();
    test_vector_file((argc == 2 ? std::filesystem::path(argv[1]) : fallback).c_str());
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_failures);
    return 1;
}
