// SPDX-License-Identifier: AGPL-3.0-only
// W76 CPU parity: runs the NEW gfx906 kernel bodies (ops/kernels/vj_prefill_turbo.hip) and the ORIGINAL kernel
// bodies (extracted verbatim from the repo by extract_orig.sh) under the cooperative work-item emulator and
// requires bit-identical outputs (every written float and every untouched sentinel). Negative controls prove the
// comparison is live. No HIP runtime, no device.
#include "vjt_emu.hpp"
#include <algorithm>
#include <bit>
#include <random>
#include <string>

// ---- original kernel bodies: tests/w76_orig_kernels.cpp (separate TU, device-equivalent fp contraction) ----
namespace orig {
void vj_vm_gemm_q4_kernel(const uint32_t* w, const uint16_t* wd, const uint32_t* x, const float* xd, float* y,
                          uint32_t rows, uint32_t cols, uint32_t M, uint32_t xd_mul);
void vj_ds41_idx_score(const float* iq, const float* ikey, const float* iw, float* score, uint32_t n, uint32_t heads,
                       uint32_t dim);
}  // namespace orig

#define __shared__ static
using std::max;
using std::min;
#define VJT_CPU_EMU 1
#include "../ops/kernels/vj_prefill_turbo.hip"

static std::mt19937 rng(76);
static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b, size_t* first = nullptr) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) { if (first) *first = i; return false; }
    return true;
}

// ---- 1. Q4 trunk GEMM -------------------------------------------------------------------------------------------------
static void test_q4(uint32_t rows, uint32_t cols, uint32_t M, uint32_t xd_mul, bool wide_scales) {
    const uint32_t nb = (cols + 31) / 32, wrow = (cols + 7) / 8;
    std::vector<uint32_t> w(size_t(rows) * wrow), x(size_t(M) * nb * 4);
    std::vector<uint16_t> wd(size_t(rows) * nb);
    std::vector<float> xd(size_t(M) * nb * xd_mul);
    for (auto& v : w) v = rng();
    for (auto& v : x) v = rng();
    std::uniform_int_distribution<int> e(wide_scales ? 0x0400 : 0x2000, wide_scales ? 0x7800 : 0x3c00);
    for (auto& v : wd) v = uint16_t(e(rng) | (rng() & 1 ? 0x8000 : 0));
    std::uniform_real_distribution<float> u(wide_scales ? -1e3f : 1e-4f, wide_scales ? 1e3f : 0.05f);
    for (auto& v : xd) v = u(rng);
    const float sentinel = std::bit_cast<float>(0x7fc0beefu);
    std::vector<float> ref(size_t(M) * rows, sentinel), got = ref;
    vjt_launch({(rows + 7) / 8, (M + 3) / 4, 1}, 256, [&] {
        orig::vj_vm_gemm_q4_kernel(w.data(), wd.data(), x.data(), xd.data(), ref.data(), rows, cols, M, xd_mul);
    });
    vjt_launch({(M + 15) / 16, rows / 8, 1}, 256, [&] {
        vj_prefill_q4_rt(w.data(), wd.data(), x.data(), xd.data(), got.data(), rows, cols, M, xd_mul);
    });
    size_t first = 0;
    const bool ok = same_bits(ref, got, &first);
    CHECK(ok, "q4 rows=%u cols=%u M=%u mul=%u: first diff at %zu ref=%a got=%a", rows, cols, M, xd_mul, first,
          ref[first], got[first]);
    // every output must have been written (no sentinel left), and an independent double reference must be close
    size_t unwritten = 0;
    double max_rel = 0;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < rows; ++r) {
            const float g = got[size_t(m) * rows + r];
            if (std::bit_cast<uint32_t>(g) == 0x7fc0beefu) { ++unwritten; continue; }
            double s = 0, mag = 0;
            for (uint32_t b = 0; b < nb; ++b) {
                int32_t d = 0;
                for (int j = 0; j < 4; ++j) d = vjt_emu::dot8(w[size_t(r) * wrow + b * 4 + j], x[size_t(m) * nb * 4 + b * 4 + j], d);
                const double t = double(d) * double(vjt_emu::f16(wd[size_t(r) * nb + b])) * double(xd[size_t(m) * nb * xd_mul + b * xd_mul]);
                s += t; mag += std::fabs(t);
            }
            if (mag > 0) max_rel = std::max(max_rel, std::fabs(s - double(g)) / mag);
        }
    CHECK(unwritten == 0, "q4: %zu outputs unwritten", unwritten);
    CHECK(max_rel < 1e-5, "q4: double-reference relative error %g", max_rel);
    // negative control: a single flipped bit must be detected
    got[got.size() / 2] = std::bit_cast<float>(std::bit_cast<uint32_t>(got[got.size() / 2]) ^ 1u);
    CHECK(!same_bits(ref, got), "q4 negative control not detected");
    std::printf("q4_rt  rows=%5u cols=%5u M=%3u xd_mul=%u scales=%s: %zu outputs bit-identical, max rel err vs fp64 %.3g\n",
                rows, cols, M, xd_mul, wide_scales ? "wide " : "model", ref.size(), max_rel);
}


// ---- 2. Indexer score -------------------------------------------------------------------------------------------------
// FP4 E2M1 grid x E8M0 block-32 scale, as fp4_act_quant(x, 32, round_scale) in the reference model.
static float fp4_round(float v, float scale) {
    static const float g[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = std::fabs(v) / scale;
    int best = 0;
    for (int i = 1; i < 8; ++i)
        if (std::fabs(g[i] - a) < std::fabs(g[best] - a)) best = i;
    return std::copysign(g[best] * scale, v);
}
static void fp4_block_quant(float* v, int n) {
    for (int b = 0; b < n; b += 32) {
        float am = 0;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(v[b + i]));
        if (am == 0) continue;
        const float scale = std::ldexp(1.0f, int(std::ceil(std::log2(am / 6.0f))));
        for (int i = 0; i < 32; ++i) v[b + i] = fp4_round(v[b + i], scale);
    }
}
struct IdxCase { uint32_t M, n_max, pos0, ratio; double outlier_rows, offgrid_rows; int block_spread; const char* name; };
static void test_idx(const IdxCase& c) {
    const uint32_t H = 32, D = 128, M = c.M, N = c.n_max;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    auto make_row = [&](float* r, float mag) {
        for (uint32_t d = 0; d < D; ++d) r[d] = nd(rng) * mag;
        if (c.block_spread > 0) {
            // adversarial exactness edge: every element at the FP4 grid maximum (6 * 2^E_b), one sign, block
            // exponents {0,1,2,4} (spread 4) for query rows and {0,2,3,5} (spread 5) for key rows -> combined
            // spread exactly 9 at the largest possible |T|; must stay on the fast path and stay bit-identical.
            static const int eq[4] = {0, 1, 2, 4}, ek[4] = {0, 2, 3, 5};
            const int* e = mag == 1.0f ? ek : eq;
            const float sg = (rng() & 1) ? 1.f : -1.f;
            for (uint32_t d = 0; d < D; ++d) r[d] = sg * 6.0f * std::ldexp(1.0f, e[d / 32] - 2);
            return;
        }
        if (u01(rng) < c.outlier_rows) r[rng() % D] *= 4096.0f;  // > 9 binades: must take the exact slow path
        fp4_block_quant(r, int(D));
        if (u01(rng) < c.offgrid_rows) r[rng() % D] += 1e-3f;     // off the FP4 grid: slow path
    };
    std::vector<float> iq(size_t(M) * H * D), ikey(size_t(N) * D), iw(size_t(M) * H);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t h = 0; h < H; ++h) make_row(&iq[(size_t(m) * H + h) * D], 0.5f + 0.1f * float(h % 7 + 1));
    for (uint32_t t = 0; t < N; ++t) make_row(&ikey[size_t(t) * D], 1.0f);
    for (auto& w : iw) w = nd(rng) * 0.3f;
    const float sentinel = std::bit_cast<float>(0x7fc0beefu);
    std::vector<float> ref(size_t(M) * N, sentinel), got = ref;
    vjturbo::IdxArgs a{};
    a.base[0] = uint64_t(iq.data()); a.stride[0] = uint64_t(H) * D * 4;
    a.base[1] = uint64_t(ikey.data()); a.stride[1] = 0;
    a.base[2] = uint64_t(iw.data()); a.stride[2] = uint64_t(H) * 4;
    a.param[1] = H; a.param[2] = D; a.param[3] = M;
    a.pos0 = c.pos0; a.ratio = c.ratio;
    auto vis = [&](uint32_t m) { return (c.pos0 + m + 1) / c.ratio; };
    // original: grid (n_max, M), exactly the vj_ds41_idx_score_m wrapper
    a.base[3] = uint64_t(ref.data()); a.stride[3] = uint64_t(N) * 4;
    vjt_launch({N, M, 1}, 256, [&] {
        const uint32_t m = blockIdx.y;
        orig::vj_ds41_idx_score(&iq[size_t(m) * H * D], ikey.data(), &iw[size_t(m) * H], &ref[size_t(m) * N], vis(m), H, D);
    });
    a.base[3] = uint64_t(got.data());
    const uint32_t vis_max = vis(M - 1);
    vjt_emu::g_idx_fast = vjt_emu::g_idx_slow = 0;
    vjt_launch({(vis_max + 127) / 128, (M + 15) / 16, 1}, 256, [&] { vj_ds41_idx_score_i8_m(a); });
    size_t first = 0;
    const bool ok = same_bits(ref, got, &first);
    CHECK(ok, "idx %s: first diff at m=%zu t=%zu ref=%a got=%a", c.name, first / N, first % N, ref[first], got[first]);
    if (!ok && std::getenv("W76_DEBUG")) {
        const size_t m = first / N, t = first % N;
        auto info = [&](const float* r) {  // E' per block, exactness
            int e[4]; bool exact = true;
            for (int b = 0; b < 4; ++b) {
                float am = 0; for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(r[b * 32 + i]));
                e[b] = am > 0 ? std::ilogb(am) - 3 : 999;
                for (int i = 0; i < 32 && am > 0; ++i) { const float mm = std::ldexp(r[b * 32 + i], -e[b]); if (mm != std::rint(mm) || std::fabs(mm) > 15) exact = false; }
            }
            std::printf("[E %d %d %d %d %s]", e[0], e[1], e[2], e[3], exact ? "exact" : "OFFGRID");
        };
        for (uint32_t h = 0; h < H; ++h) {
            const float* q = &iq[(m * H + h) * D]; const float* k = &ikey[t * D];
            float pl[8] = {}; for (int kk = 0; kk < 16; ++kk) for (int l = 0; l < 8; ++l) pl[l] = std::fmaf(q[8 * kk + l], k[8 * kk + l], pl[l]);
            const float od = ((pl[0] + pl[1]) + (pl[2] + pl[3])) + ((pl[4] + pl[5]) + (pl[6] + pl[7]));
            double ex = 0; for (uint32_t d = 0; d < D; ++d) ex += double(q[d]) * double(k[d]);
            if (double(od) != ex || h < 1) { std::printf("h=%u orig=%a exact=%a ", h, od, ex); info(q); info(k); std::printf("\n"); }
        }
    }
    size_t written = 0;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t t = 0; t < N; ++t) written += std::bit_cast<uint32_t>(ref[size_t(m) * N + t]) != 0x7fc0beefu;
    // top-512 (or all) selection agreement follows from bit-identity; also check the scores are informative
    got[first] = std::bit_cast<float>(std::bit_cast<uint32_t>(got[first]) ^ 1u);
    CHECK(!same_bits(ref, got), "idx negative control not detected");
    const double tot = double(vjt_emu::g_idx_fast + vjt_emu::g_idx_slow);
    std::printf("idx_i8 %-26s M=%3u pos0=%5u ratio=%u: %zu scores bit-identical (%zu written, rest untouched); "
                "fast path %.1f%% of thread-heads\n", c.name, M, c.pos0, c.ratio, ref.size(), written,
                tot > 0 ? 100.0 * double(vjt_emu::g_idx_fast) / tot : 0.0);
}

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    if (only.empty() || only == "q4") {
        test_q4(24, 1280, 37, 2, false);   // wq_b-like K, token tail 37 = 2x16 + 5
        test_q4(16, 3072, 16, 2, false);   // wo_b K (3 groups x 1024), exactly one token tile
        test_q4(8, 96, 5, 1, false);       // nb = 3 < 32 lanes (idle lanes contribute +0), Q8-style xd_mul = 1
        test_q4(32, 2048, 33, 2, true);    // wide scales: stresses fp32 rounding in fmaf / tree order
        test_q4(8, 8192, 19, 2, false);    // the dense() K ceiling: 8 blocks per lane
        test_q4(40, 1024, 1, 2, false);    // M = 1 (host never selects it, kernel still exact)
    }
    if (only.empty() || only == "idx") {
        test_idx({40, 64, 0, 1, 0.0, 0.0, 0, "fp4-grid ratio1 prompt-start"});
        test_idx({33, 200, 300, 2, 0.0, 0.0, 0, "fp4-grid ratio2 2 tiles+tail"});
        test_idx({20, 300, 170, 1, 0.0, 0.0, 9, "max |T|, spread 4+5 (edge)"});
        test_idx({24, 260, 200, 1, 0.08, 0.05, 0, "outliers+off-grid (slow)"});
        test_idx({16, 140, 1, 1, 1.0, 0.0, 0, "all rows >9 binades"});
    }
    std::printf(g_fail ? "W76 CPU PARITY: FAIL (%d)\n" : "W76 CPU PARITY: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
