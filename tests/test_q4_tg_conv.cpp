// SPDX-License-Identifier: AGPL-3.0-only
// Runs the actual ref and candidate kernel bodies through VegaJet's wave64
// SIMT emulator. A separate serial oracle also checks both implementations.
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_lin_attn.hip"
#include "ops/kernels/q4/vj_q4_tg_conv.hip"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using vegajet::q4::LinAttnStepKA;
uint64_t ptr(const void* p) { return reinterpret_cast<uint64_t>(p); }
struct Data {
    std::vector<float> qkv, history;
};
float wave_sum(float* x) {
    for (unsigned stride = 1; stride < 64; stride *= 2)
        for (unsigned i = 0; i < 64; i += 2 * stride) x[i] += x[i + stride];
    return x[0];
}
void reference(Data& d, const std::vector<float>& w, const std::vector<uint32_t>& ids, const std::vector<uint32_t>& pos,
               const std::vector<uint32_t>& starts, uint32_t cols, uint32_t stride, float eps) {
    for (size_t s = 0; s + 1 < starts.size(); ++s) {
        for (uint32_t t = starts[s]; t < starts[s + 1]; ++t) {
            for (uint32_t h = 0; h < 3; ++h) {
                float y[128], sq[128];
                for (uint32_t j = 0; j < 128; ++j) {
                    const uint32_t c = h * 128 + j, p = pos[t];
                    const float x = d.qkv[t * stride + c];
                    float* hist = d.history.data() + ids[t] * 4 * cols + c;
                    const float* wc = w.data() + 4 * c;
                    const float z = std::fma(wc[3], x, std::fma(wc[2], hist[((p + 3) & 3) * cols],
                                    std::fma(wc[1], hist[((p + 2) & 3) * cols], wc[0] * hist[((p + 1) & 3) * cols])));
                    y[j] = z / (1.0f + std::exp(-z));
                    sq[j] = y[j] * y[j];
                    hist[(p & 3) * cols] = x;
                }
                const float inv = h < 2 ? 1.0f / std::sqrt(wave_sum(sq) + wave_sum(sq + 64) + eps) : 1.0f;
                for (uint32_t j = 0; j < 128; ++j) d.qkv[t * stride + h * 128 + j] = y[j] * inv;
            }
        }
    }
}
void same(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    if (a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) return;
    for (size_t k = 0; k < a.size() && k < b.size(); ++k) if (std::memcmp(&a[k], &b[k], sizeof(float))) {
        std::fprintf(stderr, "%s[%zu]: %.9g != %.9g\n", what, k, double(a[k]), double(b[k]));
        break;
    }
    std::abort();  // active even in -DNDEBUG builds
}
void run(const std::vector<uint32_t>& counts, uint32_t start) {
    constexpr uint32_t cols = 384, stride = cols + 16, seq_slots = 5;
    constexpr float eps = 1e-6f;
    std::vector<uint32_t> starts{0}, ids, positions;
    uint32_t state = 0x1234abcd;
    auto sample = [&] { state = state * 1664525u + 1013904223u;
                        return float(int32_t(state >> 8) - 0x800000) * (1.0f / 4194304.0f); };
    for (size_t s = 0; s < counts.size(); ++s) {
        for (uint32_t t = 0; t < counts[s]; ++t) {
            ids.push_back(4u - uint32_t(s)); positions.push_back(start + 9 * uint32_t(s) + t);
        }
        starts.push_back(uint32_t(ids.size()));
    }
    Data base{std::vector<float>(ids.size() * stride + 11), std::vector<float>(seq_slots * 4u * cols + 11)};
    std::vector<float> w(4 * cols);
    for (float& x : base.qkv) x = sample();
    for (float& x : base.history) x = sample();
    for (float& x : w) x = sample();
    Data old = base, tiled = base;
    reference(base, w, ids, positions, starts, cols, stride, eps);
    LinAttnStepKA a{};
    a.qk_heads = 1; a.v_heads = 1; a.n_seqs = uint32_t(counts.size()); a.M = uint32_t(ids.size());
    a.qkv_stride = stride; a.conv_dim = cols; a.conv_w = ptr(w.data()); a.eps = eps;
    a.seq_ids = ptr(ids.data()); a.positions = ptr(positions.data()); a.seq_starts = ptr(starts.data());
    a.qkv = ptr(old.qkv.data()); a.conv_state = ptr(old.history.data());
    emu::launch(3, a.n_seqs, 1, 128, [&] { vj_q4_lin_conv(a); });
    same(old.qkv, base.qkv, "stock vs reference Q/K/V + padding");
    same(old.history, base.history, "stock vs reference complete history");
    a.qkv = ptr(tiled.qkv.data()); a.conv_state = ptr(tiled.history.data());
    emu::launch(3, a.n_seqs, 1, 512, [&] { vj_q4_tg_conv(a); });
    same(tiled.qkv, old.qkv, "tiled vs stock Q/K/V + padding");
    same(tiled.history, old.history, "tiled vs stock complete history");
}
}
int main() {
    for (uint32_t n : {1u, 3u, 4u, 7u, 8u, 9u, 16u, 23u, 24u, 25u, 31u, 32u, 33u, 64u, 127u, 128u})
        run({n}, 32767 + n % 4);
    run({3, 10, 7}, 0);
    run({41, 12, 31}, 8191);
    std::puts("18 bitwise tiled/stock/serial QKV + ring cases passed (Q/K/V, tails, bank wrap, offsets, multiple slots; max 128 rows).");
}
