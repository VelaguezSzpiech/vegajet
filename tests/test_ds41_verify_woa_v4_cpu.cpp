// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU parity: vj_woa_w4_verify_v4 (CPU replay of its thread->work mapping and per-thread math,
// compiled from ops/kernels/vj_ds41_verify_woa_v4.hip in VJ_WOA_V4_CPU_EMU mode) versus an independent
// transliteration of the ORIGINAL vj_woa_w4_verify_v3 compute kernel (per-lane K loop b = lane, lane+64,
// t-inner FMA chain, `z += shfl_xor(z,32); z = sum32(z)`, lane-0 fp32 / bf16-RNE store, v3 grid).
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -I<repo> tests/test_ds41_verify_woa_v4_cpu.cpp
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
namespace woa4 = vjverify::woa4;

// ---------------------------------------------------------------- independent v3 reference
int32_t ref_sdot4(uint32_t a, uint32_t b, int32_t c) {
    int64_t d = c;
    for (int i = 0; i < 4; ++i) d += int64_t(int8_t(a >> (8 * i))) * int64_t(int8_t(b >> (8 * i)));
    return static_cast<int32_t>(static_cast<uint32_t>(d));
}
// dot_q4_bias_lo / dot_q4_bias_hi from ops/kernels/vj_ds41_verify_m.hip
int32_t ref_dot_lo(const uint32_t w[4], const uint32_t xa[4]) {
    const uint32_t x0 = w[0] ^ 0x88888888u, x1 = w[1] ^ 0x88888888u;
    int32_t d = ref_sdot4(x0 & 0x0F0F0F0Fu, xa[0], 0);
    d = ref_sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa[1], d);
    d = ref_sdot4(x1 & 0x0F0F0F0Fu, xa[2], d);
    d = ref_sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa[3], d);
    return d;
}
int32_t ref_dot_hi(const uint32_t w[4], const uint32_t xb[4], int32_t d) {
    const uint32_t x2 = w[2] ^ 0x88888888u, x3 = w[3] ^ 0x88888888u;
    d = ref_sdot4(x2 & 0x0F0F0F0Fu, xb[0], d);
    d = ref_sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb[1], d);
    d = ref_sdot4(x3 & 0x0F0F0F0Fu, xb[2], d);
    d = ref_sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb[3], d);
    return d;
}
float ref_h2f(uint16_t h) {  // IEEE binary16 -> binary32 (exact)
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31u, f = h & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(float(f), -24);
    else if (e == 31) { uint32_t u = s | 0x7F800000u | (f << 13); std::memcpy(&v, &u, 4); return v; }
    else v = std::ldexp(float(f | 0x400u), int(e) - 25);
    return s ? -v : v;
}
float ref_reduce(const float in[64]) {  // z += shfl_xor(z, 32); sum32: xor 16, 8, 4, 2, 1 (own + partner)
    float a[64], b[64];
    std::memcpy(a, in, sizeof a);
    for (uint32_t mask : {32u, 16u, 8u, 4u, 2u, 1u}) {
        for (uint32_t l = 0; l < 64; ++l) b[l] = a[l] + a[l ^ mask];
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

// Transliteration of vjverify::v3::compute_woa over its launch grid ((rows+7)/8 x groups WGs of 256).
// unfused = true is a negative control (mul + add instead of fmaf).
void ref_v3(const v3::WoAArgs& a, uint32_t groups, bool unfused = false) {
    const auto& g = a.base;
    if (!(a.scratch && g.o && g.weights && g.out && g.m >= 2u && g.m <= 6u && g.rows && g.dg && !(g.dg & 31u))) return;
    const uint32_t nb = g.dg / 32u;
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
                                int32_t d = ref_dot_lo(wt, xa);
                                d = ref_dot_hi(wt, xb, d);
                                const float p = sc * xs;
                                acc[t] = unfused ? acc[t] + float(d - sum) * p : std::fmaf(float(d - sum), p, acc[t]);
                            }
                        }
                        for (uint32_t t = 0; t < 6u; ++t) lanes[t][lane] = acc[t];
                    }
                    for (uint32_t t = 0; t < g.m; ++t) {
                        const float z = ref_reduce(lanes[t]);
                        const uint64_t i = uint64_t(t) * g.out_stride + group * g.rows + r;
                        if (g.flags & 2u) reinterpret_cast<float*>(uintptr_t(g.out))[i] = z;
                        else reinterpret_cast<uint16_t*>(uintptr_t(g.out))[i] = ref_bf16(z);
                    }
                }
            }
    }
}

// ---------------------------------------------------------------- data with edge cases
uint16_t f2h_bits(float f) { return vjverify::f32_to_f16(f); }

struct Case {
    const char* name;
    uint32_t m, rows, dg, groups, flags;
    uint32_t gx;  // 0 = host default woa4::wgs_per_group
};

struct Buffers {
    std::vector<uint8_t> w;          // weights plane + fp16 scales plane
    std::vector<v3::Q8Block> x;      // prep scratch
    std::vector<uint16_t> o;         // dummy (kernel only checks non-null)
    std::vector<uint8_t> out_ref, out_new, out_new2;  // out_new2: second prefill for the coverage check
    uint64_t out_stride;
};

void fill(const Case& c, std::mt19937& rng, Buffers* B, uint32_t* specials) {
    const uint32_t nb = c.dg / 32u;
    const uint64_t wblocks = uint64_t(c.groups) * c.rows * nb;
    B->w.assign(wblocks * 16u + wblocks * 2u, 0);
    std::uniform_int_distribution<uint32_t> u32;
    auto pick = [&](uint32_t n) { return u32(rng) % n; };
    for (uint64_t i = 0; i < wblocks; ++i) {
        uint8_t* blk = B->w.data() + i * 16u;
        const uint32_t kind = pick(20);
        for (int k = 0; k < 16; ++k) {
            uint8_t v = uint8_t(u32(rng));
            if (kind == 0) v = 0x00;                 // zero codes
            else if (kind == 1) v = 0x88;            // all -8 (max magnitude)
            else if (kind == 2) v = 0x77;            // all +7
            else if (kind == 3) v = (k & 1) ? 0x78 : 0x87;
            blk[k] = v;
        }
        uint16_t h;
        const uint32_t sk = pick(40);
        if (sk == 0) h = 0x0000;                      // +0
        else if (sk == 1) h = 0x8000;                 // -0
        else if (sk == 2) h = 0x0001;                 // smallest subnormal
        else if (sk == 3) h = 0x03FF;                 // largest subnormal
        else if (sk == 4) h = 0x7BFF;                 // 65504
        else if (sk == 5) h = 0xFBFF;                 // -65504
        else if (sk == 6) h = 0x0400;                 // smallest normal
        else {
            std::uniform_real_distribution<float> d(-0.05f, 0.05f);
            h = f2h_bits(d(rng));
        }
        if (sk <= 6) ++specials[0];
        std::memcpy(B->w.data() + wblocks * 16u + i * 2u, &h, 2);
    }
    const uint64_t xblocks = uint64_t(c.groups) * c.m * nb;
    B->x.assign(xblocks, v3::Q8Block{});
    for (uint64_t i = 0; i < xblocks; ++i) {
        v3::Q8Block& q = B->x[i];
        const uint32_t kind = pick(16);
        int32_t s = 0;
        for (int k = 0; k < 32; ++k) {
            int32_t code = int32_t(u32(rng) % 255u) - 127;
            if (kind == 0) code = 0;
            else if (kind == 1) code = 127;
            else if (kind == 2) code = -127;
            else if (kind == 3) code = -128;
            q.q[k] = uint8_t(int8_t(code));
            s += code;
        }
        q.sum = s * 8;
        if (pick(25) == 0) q.sum = int32_t(u32(rng) % 2000001u) - 1000000;  // inconsistent sum: still bit-defined
        const uint32_t sk = pick(4096);
        float xs;
        if (sk < 40) xs = 0.0f;                        // ~1%: +0
        else if (sk < 80) xs = -0.0f;                  // ~1%: -0
        else if (sk < 120) xs = 1e-38f;                // ~1%: subnormal products
        else if (sk < 140) xs = 1.4e-45f;              // smallest fp32 subnormal
        else if (sk < 141) xs = 3e33f;                 // 1/4096: overflow -> inf / NaN partial sums
        else if (sk < 142) xs = -3e33f;
        else if (sk < 182) xs = 6e4f;                  // large but finite
        else {
            std::uniform_real_distribution<float> d(1e-4f, 0.1f);
            xs = d(rng);
        }
        if (sk < 182) ++specials[1];
        q.scale = xs;
        if (kind == 0) { q.scale = (sk & 1) ? -0.0f : 0.0f; q.sum = 0; }
        std::memset(reinterpret_cast<uint8_t*>(&q) + 40, 0xEE, 8);  // padding (never read)
    }
    B->o.assign(16, 0x3f80);
    B->out_stride = uint64_t(c.groups) * c.rows + 5u;  // > groups*rows (tail never written)
    const size_t width = (c.flags & 2u) ? 4u : 2u;
    B->out_ref.assign(B->out_stride * c.m * width + 64u, 0xCD);  // sentinel: detects missing / extra stores
    B->out_new = B->out_ref;
    B->out_new2.assign(B->out_ref.size(), 0x32);
}

v3::WoAArgs make_args(const Case& c, Buffers& B, std::vector<uint8_t>& out) {
    v3::WoAArgs a{};
    a.base.o = reinterpret_cast<uint64_t>(B.o.data());
    a.base.weights = reinterpret_cast<uint64_t>(B.w.data());
    a.base.out = reinterpret_cast<uint64_t>(out.data());
    a.base.m = c.m;
    a.base.rows = c.rows;
    a.base.dg = c.dg;
    a.base.o_stride = c.groups * c.dg;
    a.base.out_stride = static_cast<uint32_t>(B.out_stride);
    a.base.flags = c.flags;
    a.scratch = reinterpret_cast<uint64_t>(B.x.data());
    return a;
}

struct Cmp {
    uint64_t elems = 0, mismatches = 0, nonfinite = 0, sentinel_diff = 0;
};
Cmp compare(const Case& c, const Buffers& B) {
    Cmp r;
    const size_t width = (c.flags & 2u) ? 4u : 2u;
    r.elems = B.out_ref.size() / width;
    for (size_t i = 0; i + width <= B.out_ref.size(); i += width)
        if (std::memcmp(&B.out_ref[i], &B.out_new[i], width) != 0) ++r.mismatches;
    for (uint32_t t = 0; t < c.m; ++t)
        for (uint64_t k = 0; k < uint64_t(c.groups) * c.rows; ++k) {
            const size_t off = (t * B.out_stride + k) * width;
            if (width == 4) {
                float f;
                std::memcpy(&f, &B.out_new[off], 4);
                if (!std::isfinite(f)) ++r.nonfinite;
            } else {
                uint16_t h;
                std::memcpy(&h, &B.out_new[off], 2);
                if ((h & 0x7f80u) == 0x7f80u) ++r.nonfinite;
            }
        }
    // Coverage: an element was written iff the two v4 runs (prefill 0xCD vs 0x32) agree on it. Every
    // in-range element must be written, nothing in the out_stride tail may be.
    for (uint32_t t = 0; t < c.m; ++t)
        for (uint64_t k = 0; k < B.out_stride; ++k) {
            const size_t off = (t * B.out_stride + k) * width;
            const bool written = std::memcmp(&B.out_new[off], &B.out_new2[off], width) == 0;
            const bool in_range = k < uint64_t(c.groups) * c.rows;
            if (written != in_range) ++r.sentinel_diff;
        }
    return r;
}

}  // namespace

int main() {
    std::mt19937 rng(0x5eed4u);
    const Case cases[] = {
        {"live M=6 rows=1024 dg=4096 g=3 fp32", 6, 1024, 4096, 3, 3, 0},
        {"live M=6 rows=1024 dg=4096 g=3 bf16", 6, 1024, 4096, 3, 1, 0},
        {"M=5 rows=1024 fp32", 5, 1024, 4096, 3, 3, 0},
        {"M=4 rows=1024 fp32", 4, 1024, 4096, 3, 3, 0},
        {"M=4 rows=1024 bf16", 4, 1024, 4096, 3, 1, 0},
        {"M=3 rows=1024 fp32", 3, 1024, 4096, 3, 3, 0},
        {"M=2 rows=1024 fp32", 2, 1024, 4096, 3, 3, 0},
        {"M=2 rows=1024 bf16", 2, 1024, 4096, 3, 1, 0},
        {"ragged M=6 rows=37 fp32", 6, 37, 4096, 3, 3, 0},
        {"ragged M=6 rows=1 bf16", 6, 1, 4096, 3, 1, 0},
        {"ragged M=3 rows=1023 g=1 fp32", 3, 1023, 4096, 1, 3, 0},
        {"nb=32 (dg=1024) M=6 rows=200", 6, 200, 1024, 3, 3, 0},
        {"nb=65 (dg=2080) M=5 rows=99", 5, 99, 2080, 2, 3, 0},
        {"nb=127 (dg=4064) M=6 rows=64 bf16", 6, 64, 4064, 3, 1, 0},
        {"nb=1 (dg=32) M=2 rows=9", 2, 9, 32, 3, 3, 0},
        {"grid gx=1 M=6 rows=1024", 6, 1024, 4096, 3, 3, 1},
        {"grid gx=7 M=6 rows=1024", 6, 1024, 4096, 3, 3, 7},
        {"grid gx=128 M=6 rows=1024 (v3-sized)", 6, 1024, 4096, 3, 3, 128},
        {"grid gx=600 > pairs M=4 rows=1024", 4, 1024, 4096, 3, 3, 600},
    };
    bool all = true;
    uint32_t sp[2] = {0, 0};
    std::printf("%-40s %4s %9s %9s %9s %7s  %s\n", "case", "gx", "elems", "mismatch", "nonfinite", "cover", "result");
    for (const Case& c : cases) {
        Buffers B;
        fill(c, rng, &B, sp);
        const auto ar = make_args(c, B, B.out_ref);
        const auto an = make_args(c, B, B.out_new);
        const auto an2 = make_args(c, B, B.out_new2);
        const uint32_t gx = c.gx ? c.gx : woa4::wgs_per_group(c.rows, c.groups);
        ref_v3(ar, c.groups);
        woa4::cpu_launch(an, gx, c.groups);
        woa4::cpu_launch(an2, gx, c.groups);
        const Cmp r = compare(c, B);
        const bool ok = r.mismatches == 0 && r.sentinel_diff == 0;
        all = all && ok;
        std::printf("%-40s %4u %9llu %9llu %9llu %7llu  %s\n", c.name, gx, (unsigned long long)r.elems,
                    (unsigned long long)r.mismatches, (unsigned long long)r.nonfinite,
                    (unsigned long long)r.sentinel_diff, ok ? "PASS" : "FAIL");
    }
    std::printf("special fp16 weight scales: %u, special fp32 activation scales: %u\n", sp[0], sp[1]);

    // ------------------------------------------------------------ negative controls (must be detected)
    std::printf("\nnegative controls (each must report mismatches > 0):\n");
    bool neg_ok = true;
    const Case live = cases[0];
    auto neg = [&](const char* name, int fault, bool unfused, bool perturb) {
        Buffers B;
        uint32_t dummy[2] = {0, 0};
        std::mt19937 r2(0xbadu);
        fill(live, r2, &B, dummy);
        const auto ar = make_args(live, B, B.out_ref);
        ref_v3(ar, live.groups, unfused);
        if (perturb) {  // one code of the first ordinary Q8 block at/after (group 1, t 0, b 9)
            size_t i = 777;
            while (!(std::fabs(B.x[i].scale) >= 1e-4f && std::fabs(B.x[i].scale) <= 0.1f)) ++i;
            B.x[i].q[5] ^= 0x01;
        }
        const auto an = make_args(live, B, B.out_new);
        woa4::cpu_fault = fault;
        const auto an2 = make_args(live, B, B.out_new2);
        woa4::cpu_launch(an, woa4::wgs_per_group(live.rows, live.groups), live.groups);
        woa4::cpu_launch(an2, woa4::wgs_per_group(live.rows, live.groups), live.groups);
        woa4::cpu_fault = 0;
        const Cmp r = compare(live, B);
        const bool detected = r.mismatches > 0;
        neg_ok = neg_ok && detected;
        std::printf("  %-52s mismatches=%8llu  %s\n", name, (unsigned long long)r.mismatches,
                    detected ? "DETECTED (ok)" : "NOT DETECTED (test is blind!)");
    };
    neg("v4 with K-block order swapped (lane+64 before lane)", 1, false, false);
    neg("v4 with reduction order reversed (xor 1..32)", 2, false, false);
    neg("reference with unfused mul+add instead of fmaf", 0, true, false);
    neg("one activation code flipped in v4 input", 0, false, true);

    std::printf("\nPARITY %s, NEGATIVE CONTROLS %s\n", all ? "PASS" : "FAIL", neg_ok ? "PASS" : "FAIL");
    return (all && neg_ok) ? 0 : 1;
}
