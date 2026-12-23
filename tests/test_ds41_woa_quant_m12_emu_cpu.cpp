// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU emulation of vj_woa_w4_verify_v3_q_m12 (VJ_DS41_DENSE_TRUNK_FUSED=1)
// against independent v3 row and dense_v5_quant references, across rows/groups and
// both quant codecs, with deliberate weight corruption controls and buffer canaries.
#include "vjt_emu.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace vjverify::dev {
using namespace vjt_emu;
inline srd_t make_srd(uint64_t a) { return srd(reinterpret_cast<const void*>(a)); }
template <unsigned> uint4 ld_b128(srd_t p, unsigned off) { return ld128(p, off, 0); }
template <unsigned> unsigned ld_b16(srd_t p, unsigned off) { return ld16(p, off, 0); }
template <class T> T* gptr(uint64_t a) { return reinterpret_cast<T*>(uintptr_t(a)); }
inline float h2f(unsigned h) { return f16(uint16_t(h)); }
inline int half_dot(unsigned a, unsigned b, uint4 x, int d) {
    a ^= 0x88888888u; b ^= 0x88888888u;
    d = dot4(a & 0x0f0f0f0fu, x.x, d);
    d = dot4((a >> 4) & 0x0f0f0f0fu, x.y, d);
    d = dot4(b & 0x0f0f0f0fu, x.z, d);
    d = dot4((b >> 4) & 0x0f0f0f0fu, x.w, d);
    return d;
}
inline int dot_q4_bias_lo(uint4 w, uint4 x) { return half_dot(w.x, w.y, x, 0); }
inline int dot_q4_bias_hi(uint4 w, uint4 x, int d) { return half_dot(w.z, w.w, x, d); }
inline int swizzle(int v, unsigned mask) {
    unsigned m = 0;
    switch (mask) {
    case 0x401F: m = 16; break;
    case 0x201F: m = 8; break;
    case 0x101F: m = 4; break;
    case 0x081F: m = 2; break;
    case 0x041F: m = 1; break;
    default: std::abort();
    }
    return static_cast<int>(exchange(static_cast<uint32_t>(v), (g_cur & ~31) | ((g_cur & 31) ^ static_cast<int>(m))));
}
inline int dpp(int v, unsigned op, unsigned rows, unsigned banks, bool) {
    (void)rows; (void)banks;
    std::abort();  // this kernel has no DPP instructions
    return v + int(op) + int(banks);
}
}  // namespace vjverify::dev

#define VJ_DT_CPU_EMU 1
#define __global__
#define __shared__ static
#define __launch_bounds__(n)
#define __builtin_amdgcn_sched_barrier(n) ((void)0)
#define __builtin_amdgcn_fence(a, b) ((void)0)
#define __builtin_amdgcn_readfirstlane(v) (v)
#define __builtin_amdgcn_ds_swizzle vjverify::dev::swizzle
#define __builtin_amdgcn_mov_dpp vjverify::dev::dpp
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#include "ops/kernels/vj_ds41_verify_woa_quant_m12.hiph"
#pragma GCC diagnostic pop

namespace d = vjdt;
namespace v3 = vjverify::v3;
using namespace vjverify::dev;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int32_t ref_sdot4(uint32_t a, uint32_t b, int32_t c) {
    uint32_t d = uint32_t(c);
    for (int i = 0; i < 4; ++i) d += uint32_t(int32_t(int8_t(a >> (8 * i))) * int32_t(int8_t(b >> (8 * i))));
    return int32_t(d);
}
uint32_t lo_shift(uint32_t w, int k) {
    return (k == 0) ? (w ^ 0x88888888u) & 0x0F0F0F0Fu : ((w ^ 0x88888888u) >> 4) & 0x0F0F0F0Fu;
}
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
float h2f_ref(uint16_t h) {
    const uint32_t e = (h >> 10) & 31u, f = h & 0x3FFu;
    float v = e == 0 ? std::ldexp(float(f), -24) : std::ldexp(float(f | 0x400u), int(e) - 25);
    return (h >> 15) ? -v : v;
}
float reduce64(const float in[64]) {
    float a[64], b[64];
    std::memcpy(a, in, sizeof a);
    for (uint32_t mask : {32u, 16u, 8u, 4u, 2u, 1u}) {
        for (uint32_t i = 0; i < 64u; ++i) b[i] = a[i] + a[i ^ mask];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}
// Independent v3 row reference (per-row lane K loop {lane, lane+64, ...}, same tree).
void woa_ref(const d::WoAQuantArgs& a, uint32_t groups) {
    const auto& g = a.woa.base;
    const uint32_t nb = g.dg / 32u;
    const auto* W = reinterpret_cast<const uint8_t*>(uintptr_t(g.weights));
    const auto* S = W + uint64_t(groups) * g.rows * (g.dg / 2u);
    const auto* X = reinterpret_cast<const uint8_t*>(uintptr_t(a.woa.scratch));
    for (uint32_t group = 0; group < groups; ++group) {
        const uint8_t* XG = X + uint64_t(group) * g.m * nb * 48u;
        for (uint32_t r = 0; r < g.rows; ++r) {
            const uint32_t wbase = (group * g.rows + r) * nb;
            for (uint32_t t = 0; t < g.m; ++t) {
                float lanes[64];
                for (uint32_t lane = 0; lane < 64u; ++lane) {
                    float acc = 0.0f;
                    for (uint32_t b = lane; b < nb; b += 64u) {
                        uint32_t wt[4]; uint16_t sh;
                        std::memcpy(wt, W + uint64_t(wbase + b) * 16u, 16);
                        std::memcpy(&sh, S + uint64_t(wbase + b) * 2u, 2);
                        const float sc = h2f_ref(sh);
                        const uint8_t* q = XG + uint64_t(t * nb + b) * 48u;
                        uint32_t xa[4], xb[4], xsu; int32_t summ;
                        std::memcpy(xa, q, 16); std::memcpy(xb, q + 16, 16);
                        std::memcpy(&xsu, q + 32, 4); std::memcpy(&summ, q + 36, 4);
                        float xs; std::memcpy(&xs, &xsu, 4);
                        acc = std::fmaf(float(dot_baseline(wt, xa, xb) - summ), sc * xs, acc);
                    }
                    lanes[lane] = acc;
                }
                gptr<float>(g.out)[uint64_t(t) * g.out_stride + group * g.rows + r] = reduce64(lanes);
            }
        }
    }
}

// Standalone dense_v5_quant reference over the reference FP32 image (one 32-row block
// per (bx,group), exact max_abs4 / swizzle-max / pack / scale layout).
void quant_ref(const d::QuantArgs& q, const std::vector<float>& ref_out, uint32_t rows, uint32_t groups,
               uint32_t out_stride, std::vector<uint8_t>& qref, std::vector<uint8_t>& sref) {
    const uint32_t M = q.M, nb = q.cols / 32u;
    for (uint32_t group = 0; group < groups; ++group)
        for (uint32_t gx = 0; gx < rows / d::kWoARows; ++gx)
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t bcol = (group * rows + gx * 32u) / 32u;
                float vals[32];
                for (uint32_t j = 0; j < 32; ++j)
                    vals[j] = ref_out[uint64_t(m) * out_stride + group * rows + gx * 32u + j];
                float mx = 0.0f;
                for (uint32_t j = 0; j < 32; ++j) mx = std::fmax(mx, std::fabs(vals[j]));
                const uint32_t block = m * nb + bcol;
                if (q.format == 0u) {
                    const float inv = mx > 0.0f ? 7.0f / mx : 0.0f, dsc = mx * (1.0f / 7.0f);
                    for (uint32_t j = 0; j < 32; j += 2u) {
                        int c0 = d::dt_rne(vals[j] * inv), c1 = d::dt_rne(vals[j + 1u] * inv);
                        c0 = c0 > 7 ? 7 : (c0 < -8 ? -8 : c0);
                        c1 = c1 > 7 ? 7 : (c1 < -8 ? -8 : c1);
                        qref[block * 16u + j / 2u] = uint8_t((c0 & 15) | ((c1 & 15) << 4));
                    }
                    std::memcpy(&sref[block * 8u], &dsc, 4);
                } else {
                    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f, dsc = mx / 127.0f;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        int c = d::dt_rne(vals[j] * inv);
                        c = c > 127 ? 127 : (c < -127 ? -127 : c);
                        qref[block * 32u + j] = uint8_t(int8_t(c));
                    }
                    std::memcpy(&sref[block * 4u], &dsc, 4);
                }
            }
}

bool check(uint32_t rows, uint32_t groups, uint32_t fmt, bool corrupt) {
    constexpr uint32_t nb = 128u, M = 12u;
    std::mt19937 rng(0x1234 + rows + groups * 7 + fmt * 13);
    const uint64_t wblocks = uint64_t(groups) * rows * nb;
    std::vector<uint8_t> w(wblocks * 16u + wblocks * 2u);
    for (auto& x : w) x = uint8_t(rng());
    auto* sc = reinterpret_cast<uint16_t*>(w.data() + wblocks * 16u);
    for (uint64_t i = 0; i < wblocks; ++i) sc[i] = uint16_t(0x1c00 + (rng() % 0x1400)) | uint16_t((rng() & 1u) << 15);
    std::vector<v3::Q8Block> x(groups * M * nb);
    for (auto& b : x) {
        int32_t s = 0;
        b.scale = float(rng() % 1000 + 1) * 1e-4f;
        for (int i = 0; i < 32; ++i) { const int8_t c = int8_t(int(rng() % 255) - 127); b.q[i] = uint8_t(c); s += c; }
        b.sum = s * 8;
    }
    const auto xcopy = x;
    const uint32_t out_stride = groups * rows + 5u;
    std::vector<float> got_out(uint64_t(M) * out_stride, -77.f), ref_out(got_out);
    const uint64_t qbytes = uint64_t(M) * uint32_t(groups * rows) * (fmt == 0 ? 1u : 2u) / 2u;
    const uint64_t sbytes = uint64_t(M) * uint32_t(groups * rows) / 32u * (fmt == 0 ? 8u : 4u);
    std::vector<uint8_t> qgot(qbytes + 16, 0xA5), sgot(sbytes + 16, 0x5A);
    std::vector<uint8_t> qref(qbytes + 16, 0xA5), sref(sbytes + 16, 0x5A);
    d::WoAQuantArgs a{};
    a.woa.base = {uintptr_t(x.data()), uintptr_t(w.data()), uintptr_t(got_out.data()), M, rows, 4096,
                  groups * 4096, out_stride, 2u};
    a.woa.scratch = uintptr_t(x.data());
    a.q.src = uintptr_t(got_out.data());
    a.q.q = uintptr_t(qgot.data());
    a.q.scale = uintptr_t(sgot.data());
    a.q.stride = out_stride * 4u;
    a.q.cols = groups * rows;
    a.q.format = fmt;
    a.q.M = M;
    d::WoAQuantArgs r = a;
    r.woa.base.out = uintptr_t(ref_out.data());
    r.q.src = uintptr_t(ref_out.data());
    r.q.q = uintptr_t(qref.data());
    r.q.scale = uintptr_t(sref.data());
    woa_ref(r, groups);
    // Negative control: corrupt one weight scale after the reference, before the kernel.
    if (corrupt) sc[0] ^= 0x0001;
    gridDim = {rows / d::kWoARows, groups, 1};
    blockDim.x = d::kWoAThreads;
    for (uint32_t gy = 0; gy < groups; ++gy)
        for (uint32_t gx = 0; gx < rows / d::kWoARows; ++gx) {
            blockIdx = {gx, gy, 0};
            vjt_emu::run_block(static_cast<int>(d::kWoAThreads), [&] { d::woa_quant_m12_body(a); });
        }
    quant_ref(a.q, ref_out, rows, groups, out_stride, qref, sref);
    uint32_t bad_out = 0, bad_q = 0, bad_s = 0, bad_can = 0;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < out_stride; ++r) {
            const size_t i = size_t(m) * out_stride + r;
            bad_out += std::memcmp(&got_out[i], &ref_out[i], 4) != 0;
        }
    for (uint64_t i = 0; i < qbytes; ++i) bad_q += qgot[i] != qref[i];
    for (uint64_t i = 0; i < sbytes; ++i) bad_s += sgot[i] != sref[i];
    for (uint64_t i = qbytes; i < qbytes + 16; ++i) bad_can += qgot[i] != 0xA5;
    for (uint64_t i = sbytes; i < sbytes + 16; ++i) bad_can += sgot[i] != 0x5A;
    for (size_t i = 0; i < x.size(); ++i) bad_can += std::memcmp(&x[i], &xcopy[i], sizeof(v3::Q8Block)) != 0;
    const bool ok = corrupt ? (bad_out != 0 || bad_q != 0 || bad_s != 0)
                            : (bad_out == 0 && bad_q == 0 && bad_s == 0 && bad_can == 0);
    if (!ok)
        std::printf("woa_m12 rows=%u groups=%u fmt=%u corrupt=%d: out=%u q=%u s=%u canary=%u\n",
                    rows, groups, fmt, int(corrupt), bad_out, bad_q, bad_s, bad_can);
    return ok;
}

int main() {
    bool ok = true;
    ok &= check(32, 1, 0, false);
    ok &= check(32, 1, 1, false);
    ok &= check(64, 1, 0, false);
    ok &= check(32, 2, 1, false);
    ok &= check(32, 1, 0, true);
    ok &= check(32, 1, 1, true);
    std::puts(ok ? "WOA M12 EMU PASS" : "WOA M12 EMU FAIL");
    return ok ? 0 : 1;
}
