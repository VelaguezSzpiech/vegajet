// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU bit-identity oracle + negative-control test for vj_ds41_sol_csa_v2 vs vj_ds41_sol_csa.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

inline float csa_e4m3_scaled8(uint8_t c) { return vj_csa::e4m3_dec(c) * (1.0f / 256.0f); }
inline float csa_exp_le0(float x) {
    if (x < -88.0f) return 0.0f;
    return std::exp(x);
}

inline float wave_sum64_exact(const float v[64]) {
    float a[64];
    for (int i = 0; i < 64; ++i) a[i] = v[i];
    auto shfl_xor = [&](int mask) {
        float b[64];
        for (int i = 0; i < 64; ++i) b[i] = a[i] + a[i ^ mask];
        for (int i = 0; i < 64; ++i) a[i] = b[i];
    };
    shfl_xor(16);
    shfl_xor(8);
    shfl_xor(4);
    shfl_xor(2);
    shfl_xor(1);
    shfl_xor(32);
    return a[0];
}

inline void load_win_row(const uint8_t* row, uint32_t lane, const float lut[256], const float scale[256], float kv[8]) {
    const uint8_t* p = row + lane * 8u;
    const float bs = scale[row[512u + (lane >> 2u)]];
    for (int i = 0; i < 8; ++i) kv[i] = lut[p[i]] * bs;
}

inline void load_cmp_row(const uint8_t* row, uint32_t lane, const float fp4[16], float kv[8]) {
    uint32_t w = 0;
    std::memcpy(&w, row + lane * 4u, 4);
    const float bs = csa_e4m3_scaled8(row[256u + (lane >> 1u)]) * 256.0f;
    for (int i = 0; i < 8; ++i) kv[i] = fp4[(w >> (4u * i)) & 0x0fu] * bs;
}

struct CsaCase {
    uint32_t heads = 64, h0 = 0, lh = 22, nl = 0, nr = 2;
    uint32_t pos = 48, ratio = 1, n_sel = 512;
    uint32_t win_slots = 128, win_stride = 528, cmp_stride = 288;
    float softmax_scale = 0.0441941738f;
    std::vector<float> qh;
    std::vector<uint8_t> win;
    std::vector<uint8_t> cmp;
    std::vector<int32_t> sel;
    std::vector<float> sink;
    std::vector<float> rope;
};

// Exact CPU mirror of stock vj_ds41_sol_csa (4 WGs/head, 4-wave per-WG loop, cross-WG os planes).
void run_stock_sol_csa(const CsaCase& tc, uint32_t grid_x, std::vector<uint32_t>& oq, uint32_t& status) {
    status = 0;
    const uint32_t cv = tc.ratio ? (tc.pos + 1u) / tc.ratio : 0u;
    if (grid_x != tc.lh * 4u || tc.pos > 512u || cv > 512u || tc.nl > tc.h0 ||
        tc.nr > tc.heads - tc.h0 - tc.lh || tc.nl + tc.nr > tc.lh) {
        status = 1;
        return;
    }
    float lut[256], scale[256], fp4[16];
    for (int i = 0; i < 256; ++i) {
        lut[i] = csa_e4m3_scaled8(uint8_t(i));
        scale[i] = vj_csa::e8m0_dec(uint8_t(i)) * 256.f;
    }
    for (int i = 0; i < 16; ++i) fp4[i] = vj_csa::e2m1_dec(uint8_t(i));

    const uint32_t lo = tc.pos < 127u ? 127u - tc.pos : 0u;
    const uint32_t end = 128u + std::min(cv, tc.n_sel);

    for (uint32_t local = 0; local < tc.lh; ++local) {
        const uint32_t head = tc.h0 + local;
        float planes_acc[4][512];
        float planes_m[4], planes_l[4];
        for (uint32_t plane = 0; plane < 4; ++plane) {
            float m = -1e30f, l = 0.f;
            float acc[512]{};
            for (uint32_t base = vjsol::plane_start(lo, plane); base < end; base += 16u) {
                float scores[4]{};
                float values[4][512]{};
                bool valid[4]{};
                for (uint32_t w = 0; w < 4; ++w) {
                    const uint32_t t = base + 4u * w;
                    bool live = t < end;
                    float lane_dots[64]{};
                    if (live) {
                        int idx = 0;
                        if (t >= 128u) {
                            idx = (cv <= tc.n_sel) ? int(t - 128u) : tc.sel[t - 128u];
                            live = uint32_t(idx) < cv;
                        }
                        if (live) {
                            for (uint32_t lane = 0; lane < 64; ++lane) {
                                float kv[8];
                                if (t < 128u) {
                                    const uint32_t slot = (tc.pos + 1u + t) & 127u;
                                    load_win_row(tc.win.data() + slot * tc.win_stride, lane, lut, scale, kv);
                                } else {
                                    load_cmp_row(tc.cmp.data() + uint32_t(idx) * tc.cmp_stride, lane, fp4, kv);
                                }
                                float dot = 0.f;
                                const float* qp = tc.qh.data() + local * 512u + lane * 8u;
                                for (int j = 0; j < 8; ++j) dot += qp[j] * kv[j];
                                lane_dots[lane] = dot;
                                for (int j = 0; j < 8; ++j) values[w][lane * 8u + j] = kv[j];
                            }
                            scores[w] = wave_sum64_exact(lane_dots) * tc.softmax_scale;
                        }
                    }
                    valid[w] = live;
                }
                for (uint32_t j = 0; j < 4; ++j) {
                    if (!valid[j]) continue;
                    const float s = scores[j];
                    if (s > m) {
                        const float al = csa_exp_le0(m - s);
                        l = l * al + 1.f;
                        for (int d = 0; d < 512; ++d) acc[d] = acc[d] * al + values[j][d];
                        m = s;
                    } else {
                        const float wt = csa_exp_le0(s - m);
                        l += wt;
                        for (int d = 0; d < 512; ++d) acc[d] += wt * values[j][d];
                    }
                }
            }
            std::memcpy(planes_acc[plane], acc, sizeof acc);
            planes_m[plane] = m;
            planes_l[plane] = l;
        }
        float mx = planes_m[0];
        for (int j = 1; j < 4; ++j) if (planes_m[j] > mx) mx = planes_m[j];
        float alpha[4], sum = 0.f;
        for (int j = 0; j < 4; ++j) {
            alpha[j] = csa_exp_le0(planes_m[j] - mx);
            sum += planes_l[j] * alpha[j];
        }
        const float den = sum + csa_exp_le0(tc.sink[head] - mx);
        for (uint32_t tid = 0; tid < 256; ++tid) {
            auto outv = [&](int off) {
                const float a0 = planes_acc[0][2 * tid + off], a1 = planes_acc[1][2 * tid + off];
                const float a2 = planes_acc[2][2 * tid + off], a3 = planes_acc[3][2 * tid + off];
                const float u = std::fmaf(a1, alpha[1], a0 * alpha[0]);
                const float v = std::fmaf(a3, alpha[3], a2 * alpha[2]);
                return vj_csa::bf16_round((u + v) / den);
            };
            float u = outv(0), v = outv(1);
            if (tid >= 224u) {
                float sn, cs, rx, ry;
                vj_csa::sincosf_local(float(tc.pos) * tc.rope[tid - 224u], &sn, &cs);
                vj_csa::rope_pair(u, v, cs, sn, -1, &rx, &ry);
                u = rx; v = ry;
            }
            oq[head * 256u + tid] = uint32_t(vj_csa::f32_to_bf16(u)) | (uint32_t(vj_csa::f32_to_bf16(v)) << 16);
        }
        if (local < tc.nl + tc.nr) {
            const uint32_t clr_h = (local < tc.nl ? tc.h0 - tc.nl : tc.h0 + tc.lh - tc.nl) + local;
            for (uint32_t tid = 0; tid < 256; ++tid) oq[clr_h * 256u + tid] = 0u;
        }
    }
}

// Exact CPU mirror of vj_ds41_sol_csa_v2 (1 WG/head, 1 wave/plane, register acc[8], in-LDS merge).
void run_v2_sol_csa(const CsaCase& tc, uint32_t grid_x, bool has_os, std::vector<uint32_t>& oq, uint32_t& status) {
    status = 0;
    const uint32_t cv = tc.ratio ? (tc.pos + 1u) / tc.ratio : 0u;
    if (!has_os || grid_x != tc.lh || tc.pos > 512u || cv > 512u || tc.nl > tc.h0 ||
        tc.nr > tc.heads - tc.h0 - tc.lh || tc.nl + tc.nr > tc.lh) {
        status = 1;
        return;
    }
    float lut[256], scale[256], fp4[16];
    for (int i = 0; i < 256; ++i) {
        lut[i] = csa_e4m3_scaled8(uint8_t(i));
        scale[i] = vj_csa::e8m0_dec(uint8_t(i)) * 256.f;
    }
    for (int i = 0; i < 16; ++i) fp4[i] = vj_csa::e2m1_dec(uint8_t(i));

    const uint32_t lo = tc.pos < 127u ? 127u - tc.pos : 0u;
    const uint32_t end = 128u + std::min(cv, tc.n_sel);

    for (uint32_t local = 0; local < tc.lh; ++local) {
        const uint32_t head = tc.h0 + local;
        float planes[4][512]{};
        float pm[4], pl[4];
        for (uint32_t wave = 0; wave < 4; ++wave) {
            float m = -1e30f, l = 0.f;
            float acc[64][8]{};
            for (uint32_t t = vjsol::plane_start(lo, wave); t < end; t += 4u) {
                bool live = true;
                int idx = 0;
                if (t >= 128u) {
                    idx = (cv <= tc.n_sel) ? int(t - 128u) : tc.sel[t - 128u];
                    live = uint32_t(idx) < cv;
                }
                if (!live) continue;
                float kv_all[64][8];
                float lane_dots[64];
                for (uint32_t lane = 0; lane < 64; ++lane) {
                    if (t < 128u) {
                        const uint32_t slot = (tc.pos + 1u + t) & 127u;
                        load_win_row(tc.win.data() + slot * tc.win_stride, lane, lut, scale, kv_all[lane]);
                    } else {
                        load_cmp_row(tc.cmp.data() + uint32_t(idx) * tc.cmp_stride, lane, fp4, kv_all[lane]);
                    }
                    float dot = 0.f;
                    const float* qp = tc.qh.data() + local * 512u + lane * 8u;
                    for (int j = 0; j < 8; ++j) dot += qp[j] * kv_all[lane][j];
                    lane_dots[lane] = dot;
                }
                const float s = wave_sum64_exact(lane_dots) * tc.softmax_scale;
                if (s > m) {
                    const float al = csa_exp_le0(m - s);
                    l = l * al + 1.f;
                    for (uint32_t lane = 0; lane < 64; ++lane)
                        for (int j = 0; j < 8; ++j) acc[lane][j] = acc[lane][j] * al + kv_all[lane][j];
                    m = s;
                } else {
                    const float wt = csa_exp_le0(s - m);
                    l += wt;
                    for (uint32_t lane = 0; lane < 64; ++lane)
                        for (int j = 0; j < 8; ++j) acc[lane][j] += wt * kv_all[lane][j];
                }
            }
            for (uint32_t lane = 0; lane < 64; ++lane)
                for (int j = 0; j < 8; ++j) planes[wave][lane * 8u + j] = acc[lane][j];
            pm[wave] = m;
            pl[wave] = l;
        }
        float mx = pm[0];
        for (int j = 1; j < 4; ++j) if (pm[j] > mx) mx = pm[j];
        float alpha[4], sum = 0.f;
        for (int j = 0; j < 4; ++j) {
            alpha[j] = csa_exp_le0(pm[j] - mx);
            sum += pl[j] * alpha[j];
        }
        const float den = sum + csa_exp_le0(tc.sink[head] - mx);
        for (uint32_t tid = 0; tid < 256; ++tid) {
            auto outv = [&](int off) {
                const float a0 = planes[0][2 * tid + off], a1 = planes[1][2 * tid + off];
                const float a2 = planes[2][2 * tid + off], a3 = planes[3][2 * tid + off];
                const float u = std::fmaf(a1, alpha[1], a0 * alpha[0]);
                const float v = std::fmaf(a3, alpha[3], a2 * alpha[2]);
                return vj_csa::bf16_round((u + v) / den);
            };
            float u = outv(0), v = outv(1);
            if (tid >= 224u) {
                float sn, cs, rx, ry;
                vj_csa::sincosf_local(float(tc.pos) * tc.rope[tid - 224u], &sn, &cs);
                vj_csa::rope_pair(u, v, cs, sn, -1, &rx, &ry);
                u = rx; v = ry;
            }
            oq[head * 256u + tid] = uint32_t(vj_csa::f32_to_bf16(u)) | (uint32_t(vj_csa::f32_to_bf16(v)) << 16);
        }
        if (local < tc.nl + tc.nr) {
            const uint32_t clr_h = (local < tc.nl ? tc.h0 - tc.nl : tc.h0 + tc.lh - tc.nl) + local;
            for (uint32_t tid = 0; tid < 256; ++tid) oq[clr_h * 256u + tid] = 0u;
        }
    }
}

CsaCase make_case(uint32_t seed, uint32_t pos, uint32_t ratio, uint32_t n_sel,
                  uint32_t h0, uint32_t lh, uint32_t nl, uint32_t nr, bool add_holes) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    CsaCase tc;
    tc.pos = pos; tc.ratio = ratio; tc.n_sel = n_sel;
    tc.h0 = h0; tc.lh = lh; tc.nl = nl; tc.nr = nr;
    tc.qh.resize(lh * 512u);
    for (auto& v : tc.qh) v = dist(rng);
    tc.win.resize(tc.win_slots * tc.win_stride);
    for (size_t s = 0; s < tc.win_slots; ++s) {
        uint8_t* r = tc.win.data() + s * tc.win_stride;
        for (int i = 0; i < 512; ++i) {
            uint8_t b = uint8_t(rng() & 0xffu);
            if ((b & 0x7fu) == 0x7fu) b = 0x38u; // avoid E4M3 NaN
            r[i] = b;
        }
        for (int i = 0; i < 16; ++i) r[512 + i] = uint8_t(116 + (rng() % 7));
    }
    tc.cmp.resize(512u * tc.cmp_stride);
    for (size_t s = 0; s < 512u; ++s) {
        uint8_t* r = tc.cmp.data() + s * tc.cmp_stride;
        for (int i = 0; i < 256; ++i) r[i] = uint8_t(rng() & 0xffu);
        for (int i = 0; i < 32; ++i) {
            uint8_t b = uint8_t(0x18u + (rng() % 0x20u)); // realistic positive E4M3 scale
            r[256 + i] = b;
        }
    }
    tc.sel.resize(n_sel);
    const uint32_t cv = ratio ? (pos + 1u) / ratio : 0u;
    for (uint32_t i = 0; i < n_sel; ++i) {
        if (add_holes && (i % 7 == 0)) tc.sel[i] = -1;
        else if (add_holes && (i % 11 == 0)) tc.sel[i] = int32_t(cv + 5);
        else tc.sel[i] = cv ? int32_t(rng() % cv) : 0;
    }
    tc.sink.resize(tc.heads);
    for (auto& v : tc.sink) v = dist(rng);
    tc.rope.resize(32);
    for (int i = 0; i < 32; ++i) tc.rope[i] = std::pow(10000.0f, -float(2 * i) / 64.0f);
    return tc;
}

} // namespace

int main() {
    struct Spec { uint32_t seed, pos, ratio, n_sel, h0, lh, nl, nr; bool holes; const char* name; };
    const Spec specs[] = {
        {101,   0, 0, 512,  0, 22, 0, 2, false, "pos0_ratio0_rank0"},
        {102,   1, 1, 512, 22, 21, 6, 5, false, "pos1_ratio1_rank1"},
        {103,  48, 1, 512,  0, 22, 0, 2, false, "pos48_raw_m1_median_rank0"},
        {104,  48, 2, 512, 43, 21, 3, 0, false, "pos48_ratio2_rank2"},
        {105, 127, 1, 512,  0, 22, 0, 2, false, "pos127_window_boundary"},
        {106, 128, 1, 512, 22, 21, 6, 5, false, "pos128_first_compressed"},
        {107, 511, 1, 512,  0, 22, 0, 2, false, "pos511_ratio1_max_cv512"},
        {109, 512, 2, 512,  0, 22, 0, 2, false, "pos512_ratio2_max_pos"},
        {108, 300, 1, 128,  0, 22, 0, 2, true,  "pos300_sel_with_holes"},
    };
    for (const auto& s : specs) {
        auto tc = make_case(s.seed, s.pos, s.ratio, s.n_sel, s.h0, s.lh, s.nl, s.nr, s.holes);
        std::vector<uint32_t> ref(tc.heads * 256u, 0xdeadbeefu);
        std::vector<uint32_t> got(tc.heads * 256u, 0xdeadbeefu);
        uint32_t st_ref = 99, st_got = 99;
        run_stock_sol_csa(tc, tc.lh * 4u, ref, st_ref);
        run_v2_sol_csa(tc, tc.lh, true, got, st_got);
        if (st_ref != 0 || st_got != 0 || std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL %s: st_ref=%u st_got=%u\n", s.name, st_ref, st_got);
            return 1;
        }
        std::printf("PASS bit-exact: %s\n", s.name);
    }

    // Negative controls (MUST fail / refuse)
    {
        auto tc = make_case(201, 48, 1, 512, 0, 22, 0, 2, false);
        std::vector<uint32_t> oq(tc.heads * 256u, 0x12345678u);
        uint32_t st = 0;
        run_v2_sol_csa(tc, tc.lh * 4u, true, oq, st); // wrong grid (stock 4x)
        if (st != 1 || oq[0] != 0x12345678u) { std::fprintf(stderr, "FAIL neg_ctrl wrong_grid\n"); return 1; }
        st = 0;
        run_v2_sol_csa(tc, tc.lh, false, oq, st); // null os
        if (st != 1) { std::fprintf(stderr, "FAIL neg_ctrl null_os\n"); return 1; }
        tc.pos = 513;
        st = 0;
        run_v2_sol_csa(tc, tc.lh, true, oq, st); // pos > 512
        if (st != 1) { std::fprintf(stderr, "FAIL neg_ctrl pos513\n"); return 1; }
        // 1-bit input perturbation must break bit-identity
        auto tc1 = make_case(202, 48, 1, 512, 0, 22, 0, 2, false);
        auto tc2 = tc1;
        for (size_t s = 0; s < tc2.win_slots; ++s) tc2.win[s * tc2.win_stride + 0] ^= 0x80u;
        std::vector<uint32_t> r1(tc1.heads * 256u, 0), r2(tc1.heads * 256u, 0);
        uint32_t s1 = 0, s2 = 0;
        run_stock_sol_csa(tc1, tc1.lh * 4u, r1, s1);
        run_v2_sol_csa(tc2, tc2.lh, true, r2, s2);
        if (std::memcmp(r1.data(), r2.data(), r1.size() * 4) == 0) {
            std::fprintf(stderr, "FAIL neg_ctrl perturbation_undetected\n");
            return 1;
        }
        std::printf("PASS all 4 negative controls\n");
    }
    return 0;
}
