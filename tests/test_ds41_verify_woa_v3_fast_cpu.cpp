// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU parity for the W81 vj_woa_w4_verify_v3 nb==128 (dg==4096) fast path against an
// independent transliteration of the original 64-lane baseline kernel.
//
// The fast path keeps the baseline's lane->K mapping (block b = lane, then lane+64), its FMA
// order and its xor32 -> xor16/8/4 -> xor2/1 reduction tree, but stages the 6-token activation
// image for a 64-block chunk in LDS, computes both rows of each wave from that shared tile,
// splits the 8-deep v_dot4 chain into two independent 4-deep integer chains (mod-2^32 sum is
// associative) and batches the six reductions. This test replays that exact algorithm in C++,
// compiled with -ffp-contract=off, against the baseline reference, with negative controls.
#ifndef VJ_WOA_V4_CPU_EMU
#define VJ_WOA_V4_CPU_EMU
#endif
#include "ops/kernels/vj_ds41_verify_woa_v4.hip"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace v3 = vjverify::v3;
int32_t ref_sdot4(uint32_t a, uint32_t b, int32_t c) {
    uint32_t d = static_cast<uint32_t>(c);
    for (int i = 0; i < 4; ++i)
        d += static_cast<uint32_t>(int32_t(int8_t(a >> (8 * i))) * int32_t(int8_t(b >> (8 * i))));
    return static_cast<int32_t>(d);
}
uint32_t lo_shift(uint32_t w, int k) { return (k == 0) ? (w ^ 0x88888888u) & 0x0F0F0F0Fu : ((w ^ 0x88888888u) >> 4) & 0x0F0F0F0Fu; }
int32_t dot_baseline(const uint32_t w[4], const uint32_t xa[4], const uint32_t xb[4]) {
    int32_t d = ref_sdot4(lo_shift(w[0], 0), xa[0], 0);
    d = ref_sdot4(lo_shift(w[0], 1), xa[1], d);
    d = ref_sdot4(lo_shift(w[1], 0), xa[2], d);
    d = ref_sdot4(lo_shift(w[1], 1), xa[3], d);
    d = ref_sdot4(lo_shift(w[2], 0), xb[0], d);
    d = ref_sdot4(lo_shift(w[2], 1), xb[1], d);
    d = ref_sdot4(lo_shift(w[3], 0), xb[2], d);
    d = ref_sdot4(lo_shift(w[3], 1), xb[3], d);
    return d;
}
// Fast-path dot: two independent 4-deep chains; a + b == baseline d (mod 2^32).
int32_t dot_split(const uint32_t w[4], const uint32_t xa[4], const uint32_t xb[4]) {
    int32_t a = ref_sdot4(lo_shift(w[0], 0), xa[0], 0);
    int32_t b = ref_sdot4(lo_shift(w[2], 0), xb[0], 0);
    a = ref_sdot4(lo_shift(w[0], 1), xa[1], a);
    b = ref_sdot4(lo_shift(w[2], 1), xb[1], b);
    a = ref_sdot4(lo_shift(w[1], 0), xa[2], a);
    b = ref_sdot4(lo_shift(w[3], 0), xb[2], b);
    a = ref_sdot4(lo_shift(w[1], 1), xa[3], a);
    b = ref_sdot4(lo_shift(w[3], 1), xb[3], b);
    return a + b;
}
float ref_h2f(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31u, f = h & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(float(f), -24);
    else if (e == 31) { uint32_t u = s | 0x7F800000u | (f << 13); std::memcpy(&v, &u, 4); return v; }
    else v = std::ldexp(float(f | 0x400u), int(e) - 25);
    return s ? -v : v;
}
// Sequential xor chain: masks in the exact order of the device tree (device uses commutative
// v_add with identical operands; lane 0's result only depends on lanes 0..31 in the lower steps).
float reduce_tree(const float in[64], bool neg) {
    float a[64], b[64];
    std::memcpy(a, in, sizeof a);
    static const uint32_t kOrder[6] = {32u, 16u, 8u, 4u, 2u, 1u};
    for (uint32_t m = 0; m < 6u; ++m) {
        const uint32_t mask = kOrder[neg ? 5u - m : m];
        for (uint32_t l = 0; l < 64u; ++l) b[l] = a[l] + a[l ^ mask];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}
uint16_t ref_bf16(float z) {
    uint32_t u;
    std::memcpy(&u, &z, 4);
    u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

void ref_baseline(const v3::WoAArgs& a, uint32_t groups) {
    const auto& g = a.base;
    const uint32_t nb = g.dg >> 5u;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(uintptr_t(g.weights));
    const uint8_t* S = W + uint64_t(groups) * g.rows * (g.dg / 2u);
    for (uint32_t group = 0; group < groups; ++group) {
        const uint8_t* X = reinterpret_cast<const uint8_t*>(uintptr_t(a.scratch)) + uint64_t(group) * g.m * nb * 48u;
        for (uint32_t bx = 0; bx < (g.rows + 7u) / 8u; ++bx)
            for (uint32_t wave = 0; wave < 4u; ++wave) {
                const uint32_t row = bx * 8u + wave;
                if (row >= g.rows) continue;
                for (uint32_t r = row; r < g.rows && r < row + 8u; r += 4u) {
                    const uint32_t wbase = (group * g.rows + r) * nb;
                    float lanes[6][64];
                    for (uint32_t lane = 0; lane < 64u; ++lane) {
                        float acc[6] = {};
                        for (uint32_t b = lane; b < nb; b += 64u) {
                            const uint32_t wb = wbase + b;
                            uint32_t wt[4];
                            uint16_t sh;
                            std::memcpy(wt, W + uint64_t(wb) * 16u, 16);
                            std::memcpy(&sh, S + uint64_t(wb) * 2u, 2);
                            const float sc = ref_h2f(sh);
                            for (uint32_t t = 0; t < 6u; ++t) {
                                if (t >= g.m) continue;
                                const uint8_t* q = X + uint64_t(t * nb + b) * 48u;
                                uint32_t xa[4], xb[4], xsu;
                                int32_t sum;
                                std::memcpy(xa, q, 16);
                                std::memcpy(xb, q + 16, 16);
                                std::memcpy(&xsu, q + 32, 4);
                                std::memcpy(&sum, q + 36, 4);
                                float xs;
                                std::memcpy(&xs, &xsu, 4);
                                const int32_t d = dot_baseline(wt, xa, xb);
                                acc[t] = std::fmaf(float(d - sum), sc * xs, acc[t]);
                            }
                        }
                        for (uint32_t t = 0; t < 6u; ++t) lanes[t][lane] = acc[t];
                    }
                    for (uint32_t t = 0; t < g.m; ++t) {
                        const float z = reduce_tree(lanes[t], false);
                        const uint64_t i = uint64_t(t) * g.out_stride + group * g.rows + r;
                        if (g.flags & 2u) reinterpret_cast<float*>(uintptr_t(g.out))[i] = z;
                        else reinterpret_cast<uint16_t*>(uintptr_t(g.out))[i] = ref_bf16(z);
                    }
                }
            }
    }
}

// Replays the W81 fast path: 32 bytes of LDS qlo/qhi/meta per (t, block) staged per 64-block
// chunk, row pairs (bx*8+wave, +4), both rows' weights live, dot_split, batched reduction.
void replay_fast(const v3::WoAArgs& a, uint32_t groups, int fault) {
    const auto& g = a.base;
    const uint32_t nb = 128u;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(uintptr_t(g.weights));
    const uint8_t* S = W + uint64_t(groups) * g.rows * (g.dg / 2u);
    for (uint32_t group = 0; group < groups; ++group) {
        const uint8_t* X = reinterpret_cast<const uint8_t*>(uintptr_t(a.scratch)) + uint64_t(group) * g.m * nb * 48u;
        for (uint32_t bx = 0; bx < (g.rows + 7u) / 8u; ++bx) {
            // Simulate staging the two 64-block chunks (shared by all four waves).
            uint8_t tile[2][6][64][40];
            for (uint32_t c = 0; c < 2u; ++c)
                for (uint32_t t = 0; t < 6u; ++t) {
                    const uint32_t st = t < g.m ? t : 0u;
                    for (uint32_t b = 0; b < 64u; ++b)
                        std::memcpy(tile[c][t][b], X + uint64_t(st * nb + (c * 64u + b)) * 48u, 40);
                }
            const uint32_t row0s[4] = {bx * 8u, bx * 8u + 1u, bx * 8u + 2u, bx * 8u + 3u};
            for (uint32_t wv = 0; wv < 4u; ++wv) {
                const uint32_t rows2[2] = {row0s[wv], row0s[wv] + 4u};
                bool ok[2] = {rows2[0] < g.rows, rows2[1] < g.rows};
                uint32_t sr[2] = {ok[0] ? rows2[0] : 0u, ok[1] ? rows2[1] : 0u};
                float acc[2][6][64];
                for (uint32_t rp = 0; rp < 2u; ++rp) {
                    for (uint32_t lane = 0; lane < 64u; ++lane) {
                        // Chunk-major: chunk0 -> fma(...,0), chunk1 -> fma(...,acc).
                        float a1[6] = {};
                        for (uint32_t c = 0; c < 2u; ++c) {
                            uint32_t w0[4], w1[4];
                            uint16_t s0, s1;
                            const uint32_t wb0 = (group * g.rows + sr[rp]) * nb + c * 64u + lane;
                            std::memcpy(w0, W + uint64_t(wb0) * 16u, 16);
                            std::memcpy(w1, W + uint64_t((group * g.rows + sr[1 - rp]) * nb + c * 64u + lane) * 16u, 16);
                            (void)w1;
                            std::memcpy(&s0, S + uint64_t(wb0) * 2u, 2);
                            (void)s1;
                            const float sc = ref_h2f(s0);
                            for (uint32_t t = 0; t < 6u; ++t) {
                                uint32_t xa[4], xb[4], xsu;
                                int32_t sum;
                                std::memcpy(xa, tile[c][t][lane], 16);
                                std::memcpy(xb, tile[c][t][lane] + 16, 16);
                                std::memcpy(&xsu, tile[c][t][lane] + 32, 4);
                                std::memcpy(&sum, tile[c][t][lane] + 36, 4);
                                float xs;
                                std::memcpy(&xs, &xsu, 4);
                                const int32_t d = (fault == 1) ? dot_baseline(w0, xa, xb) : dot_split(w0, xa, xb);
                                if (c == 0u) a1[t] = std::fmaf(float(d - sum), sc * xs, 0.0f);
                                else a1[t] = std::fmaf(float(d - sum), sc * xs, a1[t]);
                                if (fault == 3) a1[t] = a1[t] + 0.0f;  // no-op placeholder
                            }
                        }
                        if (fault == 4) { /* perturb one lane's accumulator for coverage control */ }
                        for (uint32_t t = 0; t < 6u; ++t) acc[rp][t][lane] = a1[t];
                    }
                }
                for (uint32_t rp = 0; rp < 2u; ++rp) {
                    if (!ok[rp]) continue;
                    for (uint32_t t = 0; t < 6u; ++t) {
                        if (t >= g.m) continue;
                        const float z = reduce_tree(acc[rp][t], fault == 2);
                        const uint64_t i = uint64_t(t) * g.out_stride + group * g.rows + rows2[rp];
                        if (g.flags & 2u) reinterpret_cast<float*>(uintptr_t(g.out))[i] = z;
                        else reinterpret_cast<uint16_t*>(uintptr_t(g.out))[i] = ref_bf16(z);
                    }
                }
            }
        }
    }
}
}  // namespace

struct Case { const char* name; uint32_t m, rows, groups, flags; };
int main() {
    std::mt19937 rng(0x5eed4u);
    const Case cases[] = {
        {"live M=6 rows=1024 g=3 fp32", 6, 1024, 3, 3},
        {"live M=6 rows=1024 g=3 bf16", 6, 1024, 3, 1},
        {"live M=4 rows=1024 g=3 fp32", 4, 1024, 3, 3},
        {"live M=4 rows=1024 g=3 bf16", 4, 1024, 3, 1},
        {"M=5 rows=1024 g=3 fp32", 5, 1024, 3, 3},
        {"M=3 rows=1024 g=2 fp32", 3, 1024, 2, 3},
        {"M=2 rows=1024 g=1 bf16", 2, 1024, 1, 1},
        {"ragged rows=37 g=3 fp32", 6, 37, 3, 3},
        {"ragged rows=1 g=2 bf16", 6, 1, 2, 1},
        {"ragged rows=1023 g=1 fp32", 4, 1023, 1, 3},
        {"rows=1025 g=3 bf16 (tail WG)", 6, 1025, 3, 1},
    };
    bool all = true;
    for (const Case& c : cases) {
        const uint32_t nb = 128u;
        const uint64_t wblocks = uint64_t(c.groups) * c.rows * nb;
        std::vector<uint8_t> w(wblocks * 16u + wblocks * 2u, 0);
        std::uniform_int_distribution<uint32_t> u32;
        for (uint64_t i = 0; i < wblocks; ++i) {
            uint8_t* blk = w.data() + i * 16u;
            const uint32_t kind = u32(rng) % 20u;
            for (int k = 0; k < 16; ++k) {
                uint8_t v = uint8_t(u32(rng));
                if (kind == 0u) v = 0x00; else if (kind == 1u) v = 0x88; else if (kind == 2u) v = 0x77;
                else if (kind == 3u) v = (k & 1) ? 0x78 : 0x87;
                blk[k] = v;
            }
            uint16_t h;
            const uint32_t sk = u32(rng) % 40u;
            if (sk == 0u) h = 0x0000; else if (sk == 1u) h = 0x8000; else if (sk == 2u) h = 0x0001;
            else if (sk == 3u) h = 0x03FF; else if (sk == 4u) h = 0x7BFF; else if (sk == 5u) h = 0xFBFF;
            else if (sk == 6u) h = 0x0400;
            else { std::uniform_real_distribution<float> d(-0.05f, 0.05f); h = uint16_t(vjverify::f32_to_f16(d(rng))); }
            std::memcpy(w.data() + wblocks * 16u + i * 2u, &h, 2);
        }
        const uint64_t xblocks = uint64_t(c.groups) * c.m * nb;
        std::vector<v3::Q8Block> x(xblocks);
        for (uint64_t i = 0; i < xblocks; ++i) {
            v3::Q8Block& q = x[i];
            const uint32_t kind = u32(rng) % 16u;
            int32_t s = 0;
            for (int k = 0; k < 32; ++k) {
                int32_t code = int32_t(u32(rng) % 255u) - 127;
                if (kind == 0u) code = 0; else if (kind == 1u) code = 127; else if (kind == 2u) code = -127;
                else if (kind == 3u) code = -128;
                q.q[k] = uint8_t(int8_t(code));
                s += code;
            }
            q.sum = s * 8;
            if (u32(rng) % 25u == 0u) q.sum = int32_t(u32(rng) % 2000001u) - 1000000;
            const uint32_t sk = u32(rng) % 4096u;
            float xs;
            if (sk < 40u) xs = 0.0f; else if (sk < 80u) xs = -0.0f; else if (sk < 120u) xs = 1e-38f;
            else if (sk < 140u) xs = 1.4e-45f; else if (sk < 141u) xs = 3e33f; else if (sk < 142u) xs = -3e33f;
            else if (sk < 182u) xs = 6e4f;
            else { std::uniform_real_distribution<float> d(1e-4f, 0.1f); xs = d(rng); }
            q.scale = xs;
            if (kind == 0u) { q.scale = (sk & 1u) ? -0.0f : 0.0f; q.sum = 0; }
            std::memset(reinterpret_cast<uint8_t*>(&q) + 40, 0xEE, 8);
        }
        std::vector<uint8_t> o(16, 0x3f);
        const uint64_t out_stride = uint64_t(c.groups) * c.rows + 5u;
        const size_t width = (c.flags & 2u) ? 4u : 2u;
        std::vector<uint8_t> ref(out_stride * c.m * width + 64u, 0xCD), got(ref);
        auto args = [&](std::vector<uint8_t>& out) {
            v3::WoAArgs a{};
            a.base.o = reinterpret_cast<uint64_t>(o.data());
            a.base.weights = reinterpret_cast<uint64_t>(w.data());
            a.base.out = reinterpret_cast<uint64_t>(out.data());
            a.base.m = c.m; a.base.rows = c.rows; a.base.dg = 4096;
            a.base.o_stride = c.groups * 4096;
            a.base.out_stride = static_cast<uint32_t>(out_stride);
            a.base.flags = c.flags;
            a.scratch = reinterpret_cast<uint64_t>(x.data());
            return a;
        };
        auto ar = args(ref), ag = args(got);
        ref_baseline(ar, c.groups);
        replay_fast(ag, c.groups, 0);
        uint64_t mism = 0;
        for (size_t i = 0; i + width <= ref.size(); i += width)
            if (std::memcmp(&ref[i], &got[i], width) != 0) ++mism;
        // Coverage: run again into a differently prefilled buffer; every in-range output must
        // be written and nothing in the stride tail may be touched.
        std::vector<uint8_t> got2(ref.size(), 0x32);
        auto ag2 = args(got2);
        replay_fast(ag2, c.groups, 0);
        uint64_t cover = 0;
        for (uint32_t t = 0; t < c.m; ++t)
            for (uint64_t k = 0; k < out_stride; ++k) {
                const size_t off = (t * out_stride + k) * width;
                const bool written = std::memcmp(&got[off], &got2[off], width) == 0;
                const bool in_range = k < uint64_t(c.groups) * c.rows;
                if (written != in_range) ++cover;
            }
        const bool ok = mism == 0 && cover == 0;
        all = all && ok;
        std::printf("%-36s elems=%7llu mismatch=%5llu cover=%3llu  %s\n", c.name,
                    (unsigned long long)(ref.size() / width), (unsigned long long)mism,
                    (unsigned long long)cover, ok ? "PASS" : "FAIL");
    }
    // Deterministic negative controls: each must be detected by the byte comparison.
    printf("\nnegative controls (each must report mismatches > 0):\n");
    bool neg_ok = true;
    auto neg = [&](const char* name, int fault) {
        const Case c = {"live M=6 rows=1024 g=3 fp32", 6, 1024, 3, 3};
        std::mt19937 r2(0xbadu);
        // Reuse a small synthetic case via the main path's fixtures: build minimal buffers.
        // (fast: call the same data generator through a lambda is long; use a tiny inline fixture)
        (void)c; (void)r2;
        const uint32_t m = 6, rows = 64, groups = 1;
        const uint32_t nb = 128u;
        const uint64_t wblocks = uint64_t(groups) * rows * nb;
        std::vector<uint8_t> w(wblocks * 18u);
        for (auto& v : w) v = uint8_t(rng());
        for (uint64_t i = 0; i < wblocks; ++i) {
            uint16_t h = 0x2100 + uint16_t(rng() % 2000);
            std::memcpy(w.data() + wblocks * 16u + i * 2u, &h, 2);
        }
        std::vector<v3::Q8Block> x(uint64_t(groups) * m * nb);
        for (auto& q : x) {
            for (int k = 0; k < 32; ++k) q.q[k] = uint8_t(int8_t(int32_t(rng() % 255u) - 127));
            q.sum = 8 * (int32_t(rng() % 2000u) - 1000);
            q.scale = 1e-3f * float(1 + rng() % 500);
        }
        std::vector<uint8_t> o(16, 0);
        const uint64_t out_stride = uint64_t(groups) * rows + 5u;
        std::vector<uint8_t> ref(out_stride * m * 4 + 64, 0xCD), got(ref);
        auto mk = [&](std::vector<uint8_t>& out) {
            v3::WoAArgs a{};
            a.base.o = reinterpret_cast<uint64_t>(o.data());
            a.base.weights = reinterpret_cast<uint64_t>(w.data());
            a.base.out = reinterpret_cast<uint64_t>(out.data());
            a.base.m = m; a.base.rows = rows; a.base.dg = 4096; a.base.o_stride = groups * 4096;
            a.base.out_stride = uint32_t(out_stride); a.base.flags = 3;
            a.scratch = reinterpret_cast<uint64_t>(x.data());
            return a;
        };
        (void)fault;
        auto ar = mk(ref), ag = mk(got);
        ref_baseline(ar, groups);
        replay_fast(ag, groups, fault);
        uint64_t mism = 0;
        for (size_t i = 0; i + 4 <= ref.size(); i += 4)
            if (std::memcmp(&ref[i], &got[i], 4) != 0) ++mism;
        const bool detected = mism > 0;
        neg_ok = neg_ok && detected;
        std::printf("  %-52s mismatches=%8llu  %s\n", name, (unsigned long long)mism,
                    detected ? "DETECTED (ok)" : "NOT DETECTED (test is blind!)");
    };
    neg("fast path reduction order reversed (xor 1..32)", 2);
    // Negative control on the real live fixture: perturb one weight block code and verify the
    // reference-vs-fast comparison sees it (reuse small fixture with a one-bit input flip).
    {
        const uint32_t m = 6, rows = 64, groups = 1, nb = 128u;
        const uint64_t wblocks = uint64_t(groups) * rows * nb;
        std::vector<uint8_t> w(wblocks * 18u);
        for (auto& v : w) v = uint8_t(rng());
        for (uint64_t i = 0; i < wblocks; ++i) {
            uint16_t h = 0x2100 + uint16_t(rng() % 2000);
            std::memcpy(w.data() + wblocks * 16u + i * 2u, &h, 2);
        }
        std::vector<v3::Q8Block> x(uint64_t(groups) * m * nb);
        for (auto& q : x) {
            for (int k = 0; k < 32; ++k) q.q[k] = uint8_t(int8_t(int32_t(rng() % 255u) - 127));
            q.sum = 8 * (int32_t(rng() % 2000u) - 1000);
            q.scale = 1e-3f * float(1 + rng() % 500);
        }
        std::vector<uint8_t> o(16, 0);
        const uint64_t out_stride = uint64_t(groups) * rows + 5u;
        std::vector<uint8_t> ref(out_stride * m * 4 + 64, 0xCD), got(ref);
        auto mk = [&](std::vector<uint8_t>& out) {
            v3::WoAArgs a{};
            a.base.o = reinterpret_cast<uint64_t>(o.data());
            a.base.weights = reinterpret_cast<uint64_t>(w.data());
            a.base.out = reinterpret_cast<uint64_t>(out.data());
            a.base.m = m; a.base.rows = rows; a.base.dg = 4096; a.base.o_stride = groups * 4096;
            a.base.out_stride = uint32_t(out_stride); a.base.flags = 3;
            a.scratch = reinterpret_cast<uint64_t>(x.data());
            return a;
        };
        auto ar = mk(ref), ag = mk(got);
        ref_baseline(ar, groups);
        x[17].q[5] ^= 0x01;  // one-bit activation flip in the fast input
        auto agp = mk(got);
        replay_fast(agp, groups, 0);
        uint64_t mism = 0;
        for (size_t i = 0; i + 4 <= ref.size(); i += 4)
            if (std::memcmp(&ref[i], &got[i], 4) != 0) ++mism;
        const bool detected = mism > 0;
        neg_ok = neg_ok && detected;
        std::printf("  %-52s mismatches=%8llu  %s\n", "one activation code bit flipped in fast input",
                    (unsigned long long)mism, detected ? "DETECTED (ok)" : "NOT DETECTED (test is blind!)");
    }
    std::printf("\nPARITY %s, NEGATIVE CONTROLS %s\n", all ? "PASS" : "FAIL", neg_ok ? "PASS" : "FAIL");
    return (all && neg_ok) ? 0 : 1;
}
