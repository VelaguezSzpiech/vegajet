// SPDX-License-Identifier: AGPL-3.0-only
// CPU SIMT emulator verification: runs EVERY Qwen4-35B-A3B .hip kernel verbatim on host
// via tools/m5n/emu.hpp and verifies numerical parity against tools/q4/q4_ref.hpp!
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_gemv.hip"
#include "ops/kernels/q4/vj_q4_hc_ple.hip"
#include "ops/kernels/q4/vj_q4_lin_attn.hip"
#include "ops/kernels/q4/vj_q4_full_attn.hip"
#include "ops/kernels/q4/vj_q4_moe.hip"
#include "ops/kernels/q4/vj_q4_kquant.hip"
#include "ops/kernels/q4/vj_q4_moe_grp.hip"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "tools/q4/q4_ref.hpp"
#include "tools/q4/q4_draft_inputs.hpp"
#include "tools/q4/q4_draft_vocab.hpp"

using namespace vegajet::q4;

static uint64_t addr(const void* p) { return reinterpret_cast<uint64_t>(p); }

static float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

static float cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return float(dot / (std::sqrt(na * nb) + 1e-12));
}

static void test_emu_gemv_q8_q4() {
    const uint32_t R = 64, K = 2048, M = 6;
    QMat w8 = synth_qmat(R, K, kWFmtQ8, 1001, 0.05f);
    QMat w4 = synth_qmat(R, K, kWFmtQ4, 1002, 0.05f);
    auto xf = synth_f32(M * K, 1003, -1.0f, 1.0f);

    std::vector<int8_t> xq(M * K);
    std::vector<float> xd(M * (K / 32));
    std::vector<int32_t> xs(M * (K / 32));
    for (uint32_t m = 0; m < M; ++m)
        quantize_act(xf.data() + m * K, K, xq.data() + m * K, xd.data() + m * (K / 32), xs.data() + m * (K / 32));

    std::vector<float> ref8(M * R), ref4(M * R);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < R; ++r) {
            ref8[m * R + r] = qmat_dot_row(w8, r, xq.data() + m * K, xd.data() + m * (K / 32), xs.data() + m * (K / 32));
            ref4[m * R + r] = qmat_dot_row(w4, r, xq.data() + m * K, xd.data() + m * (K / 32), xs.data() + m * (K / 32));
        }
    }

    // M=1 Q8 & Q4
    std::vector<float> y1_8(R), y1_4(R);
    GemvKA ka8{addr(w8.wq.data()), addr(w8.wd.data()), addr(xq.data()), addr(xd.data()), addr(xs.data()),
               addr(y1_8.data()), R, K, 1, K, R, kWFmtQ8, 0, 2};
    emu::launch(R / 8, 1, 1, 256, [&] { vj_q4_gemv_m1_q8(ka8); });
    GemvKA ka4{addr(w4.wq.data()), addr(w4.wd.data()), addr(xq.data()), addr(xd.data()), addr(xs.data()),
               addr(y1_4.data()), R, K, 1, K, R, kWFmtQ4, 0, 2};
    emu::launch(R / 8, 1, 1, 256, [&] { vj_q4_gemv_m1_q4(ka4); });

    std::vector<float> r0_8(ref8.begin(), ref8.begin() + R);
    std::vector<float> r0_4(ref4.begin(), ref4.begin() + R);
    assert(max_diff(y1_8, r0_8) < 1e-4f);
    assert(max_diff(y1_4, r0_4) < 1e-4f);

    // Batched M=6 & M=16: Q8 (TM=4, TM=8, TM=16) & Q4 (TM=4)
    std::vector<float> ym4_8(M * R), ym8_8(M * R), ym4_4(M * R);
    ka8.M = M; ka8.y = addr(ym4_8.data());
    emu::launch(R / 8, (M + 3) / 4, 1, 256, [&] { vj_q4_gemv_m4_q8(ka8); });
    ka8.y = addr(ym8_8.data());
    emu::launch(R / 8, (M + 7) / 8, 1, 256, [&] { vj_q4_gemv_m8_q8(ka8); });
    std::vector<float> ym16_8(M * R);
    GemvKA ka16 = ka8; ka16.rg = 4; ka16.y = addr(ym16_8.data());
    emu::launch(R / 16, (M + 15) / 16, 1, 1024, [&] { vj_q4_gemv_m16_q8(ka16); });
    ka4.M = M; ka4.y = addr(ym4_4.data());
    emu::launch(R / 8, (M + 3) / 4, 1, 256, [&] { vj_q4_gemv_m4_q4(ka4); });

    assert(max_diff(ym4_8, ref8) < 1e-4f);
    assert(max_diff(ym8_8, ref8) < 1e-4f);
    assert(max_diff(ym16_8, ref8) < 1e-4f);
    assert(max_diff(ym4_4, ref4) < 1e-4f);
    std::printf("test_emu_gemv_q8_q4 (M=1,4,6,8,16): PASS (max_diff < 1e-4)\n");
}

static void test_emu_gemv_m4_exact() {
    constexpr uint32_t rows = 29, ys = 32;
    for (uint32_t k : {1024u, 1280u, 1536u, 2048u, 4096u}) {
        for (uint32_t m : {1u, 3u, 4u, 7u}) {
            const uint32_t xs = k + 32u;
            auto w = synth_qmat(rows, k, kWFmtQ8, 8151 + k + m, .03f);
            auto x = synth_f32(m * xs, 8152 + k + m, -1.f, 1.f);
            std::vector<int8_t> q(m * xs);
            std::vector<float> d(m * xs / 32u);
            std::vector<int32_t> sums(m * xs / 32u);
            quantize_act(x.data(), m * xs, q.data(), d.data(), sums.data());
            const uint32_t flags = (m == 3u) ? (kGemvAdd | kGemvScaleQuarter) : 0u;
            std::vector<float> one(m * ys, 0.5f), m4(one), set4(one);
            for (uint32_t i = 0; i < m; ++i) {
                GemvKA o{addr(w.wq.data()), addr(w.wd.data()), addr(q.data() + i * xs), addr(d.data() + i * (xs / 32u)), 0,
                         addr(one.data() + i * ys), rows, k, 1, xs, ys, kWFmtQ8, flags, 1};
                emu::launch((rows + 3u) / 4u, 1, 1, 256, [&] { vj_q4_gemv_m1_q8(o); });
                if (k <= 2048u) {
                    std::vector<float> tile(ys, 0.5f);
                    o.y = addr(tile.data());
                    emu::launch((rows+3u)/4u, 1, 1, 256, [&] { vj_q4_out1_tile(o); });
                    assert(!std::memcmp(tile.data(), one.data()+i*ys, ys*sizeof(float)));
                    std::fill(tile.begin(), tile.end(), .5f);
                    emu::launch((rows+3u)/4u, 1, 1, 256, [&] { vj_q4_out1_full(o); });
                    assert(!std::memcmp(tile.data(), one.data()+i*ys, ys*sizeof(float)));
                }
            }
            const uint32_t rg = (m == 7u) ? 2u : 1u;
            GemvKA a{addr(w.wq.data()), addr(w.wd.data()), addr(q.data()), addr(d.data()), 0,
                     addr(m4.data()), rows, k, m, xs, ys, kWFmtQ8, flags, rg};
            emu::launch((rows + rg * 4u - 1u) / (rg * 4u), (m + 3u) / 4u, 1, 256, [&] { vj_q4_gemv_m4_q8(a); });
            GemvSetKA set{};
            set.xq = a.xq; set.xd = a.xd; set.cols = k; set.M = m; set.x_stride = xs; set.n_segs = 2;
            const uint32_t wg0 = (11u + 3u) / 4u;
            const uint32_t wg1 = (rows - 11u + 3u) / 4u;
            set.seg[0] = {a.wq, a.wd, addr(set4.data()), 11u, ys, kWFmtQ8, flags, wg0, 1u};
            set.seg[1] = {a.wq + 11u * k, a.wd + 11u * (k / 16u), addr(set4.data() + 11u), rows - 11u, ys, kWFmtQ8, flags, wg0 + wg1, 1u};
            emu::launch(wg0 + wg1, (m + 3u) / 4u, 1, 256, [&] { vj_q4_gemv_set_m4_q8(set); });
            assert(!std::memcmp(one.data(), m4.data(), one.size() * sizeof(float)));
            assert(!std::memcmp(one.data(), set4.data(), one.size() * sizeof(float)));
            std::vector<float> set1(m * ys, 0.5f);
            set.M = 1;
            for (uint32_t t = 0; t < m; ++t) {
                set.xq = addr(q.data() + t * xs);
                set.xd = addr(d.data() + t * (xs / 32u));
                set.seg[0].y = addr(set1.data() + t * ys);
                set.seg[1].y = addr(set1.data() + t * ys + 11u);
                emu::launch(wg0 + wg1, 1, 1, 256, [&] {
                    if (k == 2048u) vj_q4_set1_tile(set);
                    else vj_q4_gemv_set_m1_q8(set);
                });
            }
            assert(!std::memcmp(one.data(), set1.data(), one.size() * sizeof(float)));
            if (k == 2048u) {
                // Boundary in the middle of a group; also test an odd group count.
                for (uint32_t count : {1u, 2u}) {
                    set.n_segs = count;
                    auto* out = set1.data() + (m-1u)*ys;
                    std::fill_n(out, ys, .5f);
                    emu::launch((set.seg[count-1].wg_end+1u)/2u, 1, 1, 512, [&] { vj_q4_set1_eight(set); });
                    assert(!std::memcmp(one.data()+(m-1u)*ys, out, (count == 1 ? 11u : ys)*sizeof(float)));
                }
            }
        }
    }
    std::printf("test_emu_gemv_m4_exact (K=1024,1280,1536,2048,4096 M=1,3,4,7): BIT-EXACT PASS\n");
}

static void test_emu_bf16_exact() {
    constexpr uint32_t rows = 19, ys = 24;
    for (uint32_t m : {3u, 4u, 17u, 32u}) {
        const uint32_t k = m == 3 ? 512u : 2048u, xs = k + 32u;
        auto x = synth_f32(m * xs, 8820 + m, -1.f, 1.f);
        auto w = synth_bf16(rows * k, 8821 + m, .1f);
        auto ref = synth_f32(m * ys, 8822 + m, -1.f, 1.f), got = ref;
        GemvKKA a{addr(w.data()), 0, 0, addr(x.data()), 0, 0, addr(got.data()),
                  rows, k, m, xs, ys, kGemvAdd, 2u, 0};
        emu::launch(2, (m + 3u) / 4u, 1, 512, [&] { vj_q4_gemv_bf16_m4(a); });
        a.M = 1u;
        for (uint32_t t = 0; t < m; ++t) {
            a.xq = addr(x.data() + t * xs);
            a.y = addr(ref.data() + t * ys);
            emu::launch(3, 1, 1, 256, [&] { vj_q4_gemv_bf16(a); });
        }
        assert(!std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)));
    }
    std::puts("test_emu_bf16_exact: BIT-EXACT PASS");
}

// Independent decoder for the original exchange wire format. Poison the
// unused quarter and both guard cells, and verify both peers separately.
struct SendTest {
    uint64_t a[1026]{}, b[1026]{};
    ProducerCells dst{a+1,b+1,63999u,0};
    void check(const float* ref) const {
        assert(!a[0] && !b[0] && !std::memcmp(a,b,sizeof(a)));
        for (uint32_t lane = 0; lane < 256; ++lane) {
            for (uint32_t i = 0; i < 3; ++i) {
                uint64_t word = uint64_t(dst.tag)<<48;
                for (uint32_t j = 0; j < 3 && i*3+j < 8; ++j) {
                    const _Float16 h = static_cast<_Float16>(ref[(i*3+j)*256+lane]);
                    word |= uint64_t(__builtin_bit_cast(uint16_t,h))<<(16*j);
                }
                assert(a[1+i*256+lane] == word);
            }
        }
        for (uint32_t i = 769; i < 1026; ++i) assert(!a[i]);
    }
};

static void test_send_out() {
    for (uint32_t k : {1280u,1536u}) {
        auto w = synth_qmat(kD,k,kWFmtQ8,8111,.03f);
        auto x = synth_f32(k,8112,-1.f,1.f);
        std::vector<int8_t> q(k);
        std::vector<float> d(k/32), ref(kD), out(kD,NAN);
        std::vector<int32_t> s(k/32);
        quantize_act(x.data(),k,q.data(),d.data(),s.data());
        GemvKA a{addr(w.wq.data()),addr(w.wd.data()),addr(q.data()),addr(d.data()),addr(s.data()),
                 addr(ref.data()),kD,k,1,k,kD,kWFmtQ8,0,1};
        emu::launch(kD/4,1,1,256,[&] { vj_q4_gemv_m1_q8(a); });
        SendTest cells;
        a.y = addr(out.data());
        SendOutKA ka{a,cells.dst};
        emu::launch(kD/16,1,1,1024,[&] { vj_q4_send_out(ka); });
        assert(!std::memcmp(out.data(),ref.data(),kD*sizeof(float)));
        cells.check(ref.data());
    }
}

static void test_emu_tile16() {
    constexpr uint32_t rows = 29, ys = 32;
    for (uint32_t k : {1280u, 1536u, 2048u}) {
        const uint32_t m = k == 1280 ? 17u : 32u, xs = k+32;
        auto w = synth_qmat(rows, k, kWFmtQ8, 8201, .03f);
        auto x = synth_f32(m*xs, 8202, -1.f, 1.f);
        std::vector<int8_t> q(m*xs);
        std::vector<float> d(m*xs/32);
        std::vector<int32_t> sums(m*xs/32);
        quantize_act(x.data(), m*xs, q.data(), d.data(), sums.data());
        std::vector<float> ref(m*ys, 1.f), single(ref), sibling(ref), one(ref);
        const uint32_t flags = kGemvAdd | kGemvScaleQuarter;
        emu::launch((rows+3)/4, (m+15)/16, 1, 256, [&] {
            gemv_batched_q8_body<16>(w.wq.data(), w.wd.data(), q.data(), d.data(), ref.data(),
                                     rows, k, m, xs, ys, flags, blockIdx.x, 1, blockIdx.y*16);
        });
        GemvKA a{addr(w.wq.data()), addr(w.wd.data()), addr(q.data()), addr(d.data()), 0,
                 addr(single.data()), rows, k, m, xs, ys, kWFmtQ8, flags, 4};
        for (uint32_t t = 0; t < m; ++t) {
            GemvKA row = a;
            row.M = 1; row.rg = 1; row.xq = addr(q.data()+t*xs); row.xd = addr(d.data()+t*(xs/32));
            row.y = addr(one.data()+t*ys);
            emu::launch((rows+3)/4, 1, 1, 256, [&] { vj_q4_gemv_m1_q8(row); });
        }
        assert(!std::memcmp(ref.data(), one.data(), ref.size()*sizeof(float)));
        emu::launch(2, (m+15)/16, 1, 1024, [&] { vj_q4_gemv_m16_q8(a); });
        const auto old_single = single;
        std::fill(single.begin(), single.end(), 1.f);
        emu::launch(2, (m+15)/16, 1, 1024, [&] { vj_q4_out16_pair(a); });
        assert(!std::memcmp(old_single.data(), single.data(), single.size()*sizeof(float)));
        GemvSetKA set{};
        set.xq = a.xq; set.xd = a.xd; set.cols = k; set.M = m; set.x_stride = xs; set.n_segs = 2;
        set.seg[0] = {a.wq, a.wd, addr(sibling.data()), 11, ys, kWFmtQ8, flags, 1, 4};
        set.seg[1] = {a.wq+11*k, a.wd+11*k/16, addr(sibling.data()+11), rows-11, ys, kWFmtQ8, flags, 3, 4};
        emu::launch(3, (m+15)/16, 1, 1024, [&] { vj_q4_gemv_set_m16_q8(set); });
        assert(!std::memcmp(ref.data(), single.data(), ref.size()*sizeof(float)));
        assert(!std::memcmp(ref.data(), sibling.data(), ref.size()*sizeof(float)));
        if (k == 2048) {
            const auto old = sibling;
            for (uint32_t count : {17u, 21u, 24u, 32u}) {
                set.M = count;
                std::fill(sibling.begin(), sibling.end(), 1.f);
                emu::launch(3, (count+15)/16, 1, 1024, [&] { vj_q4_set16_pair(set); });
                assert(!std::memcmp(old.data(), sibling.data(), count*ys*sizeof(float)));
                for (size_t j = count*ys; j < sibling.size(); ++j) assert(sibling[j] == 1.f);
                std::fill(sibling.begin(), sibling.end(), 1.f);
                emu::launch(3, (count+15)/16, 1, 1024, [&] { vj_q4_set_tail(set); });
                assert(!std::memcmp(old.data(), sibling.data(), count*ys*sizeof(float)));
                for (size_t j = count*ys; j < sibling.size(); ++j) assert(sibling[j] == 1.f);
            }
        }
        if (k == 2048) {
            set.seg[0].rg = set.seg[1].rg = 2;
            set.seg[0].wg_end = 2; set.seg[1].wg_end = 5;
            for (uint32_t count = 5; count <= 8; ++count) {
                set.M = count;
                std::fill(sibling.begin(), sibling.end(), 1.f);
                emu::launch(5, 1, 1, 512, [&] { vj_q4_set8_pair(set); });
                assert(!std::memcmp(one.data(), sibling.data(), count*ys*sizeof(float)));
                for (size_t j = count*ys; j < sibling.size(); ++j) assert(sibling[j] == 1.f);
            }
        }
        for (uint32_t count = 5; count <= 8; ++count) {
            a.M = count;
            std::fill(single.begin(), single.end(), 1.f);
            emu::launch(4, 1, 1, 512, [&] { vj_q4_out8_pair(a); });
            assert(!std::memcmp(one.data(), single.data(), count*ys*sizeof(float)));
            for (size_t j = count*ys; j < single.size(); ++j) assert(single[j] == 1.f);
        }
        for (uint32_t count : {17u, 21u, 24u}) {
            if (count > m) continue;
            a.M = count;
            std::fill(single.begin(), single.end(), 1.f);
            emu::launch(2, 2, 1, 1024, [&] { vj_q4_out_tail(a); });
            assert(!std::memcmp(one.data(), single.data(), count*ys*sizeof(float)));
            for (size_t j = count*ys; j < single.size(); ++j) assert(single[j] == 1.f);
        }
        // Route both one- and two-pass segments through the M8 set kernel.
        for (uint32_t count : {5u, 8u, 9u}) {
            set.M = count;
            set.seg[0].rg = 1u; set.seg[0].wg_end = 3u;
            set.seg[1].rg = 2u; set.seg[1].wg_end = 6u;
            std::fill(sibling.begin(), sibling.end(), 1.f);
            emu::launch(6, (count + 7u) / 8u, 1, 256, [&] { vj_q4_gemv_set_m8_q8(set); });
            assert(!std::memcmp(one.data(), sibling.data(), count * ys * sizeof(float)));
            for (size_t j = count * ys; j < sibling.size(); ++j) assert(sibling[j] == 1.f);
        }
        std::printf("test_emu_tile16 M=%u K=%u: BIT-EXACT PASS\n", m, k);
    }
}

static void test_emu_hc_streams() {
    auto w = synth_qmat(kHcDim, kHcLr, kWFmtQ8, 8401, .02f);
    auto stripe = w;
    for (uint32_t j = 0; j < kD; ++j) for (uint32_t s = 0; s < kHc; ++s) {
        std::copy_n(w.wq.data()+(s*kD+j)*256, 256, stripe.wq.data()+(j*kHc+s)*256);
        std::copy_n(w.wd.data()+(s*kD+j)*8, 8, stripe.wd.data()+(j*kHc+s)*8);
    }
    for (uint32_t stride : {256u,260u}) {
        auto raw = synth_f32(stride, 8407, -1.f, 1.f);
        auto xn = synth_f32(kHcDim, 8408, -1.f, 1.f);
        auto run = [&](bool packed) {
            auto& mat = packed ? stripe : w;
            std::vector<uint32_t> out(kD + kD/4 + 128 + kHc);
            auto* d = out.data()+kD+kD/4;
            HcUpMixKA a{addr(mat.wq.data()),addr(mat.wd.data()),addr(raw.data()),stride == 260 ? addr(d+128) : 0,
                        addr(xn.data()),addr(out.data()),addr(out.data()+kD),addr(d),addr(d+64),1,stride,kWFmtQ8,0};
            if (packed) emu::launch(64,1,1,1024,[&] { vj_q4_hc_stripe1(a); });
            else emu::launch(64,1,1,1024,[&] { vj_q4_hc_gate_first(a); });
            return out;
        };
        assert(run(true) == run(false));
    }
    for (uint32_t m : {2u, 3u, 4u, 5u, 6u, 8u, 9u, 13u, 16u, 17u, 23u, 32u}) {
        const uint32_t stride = m == 9 ? 256 : 260;
        auto raw = synth_f32(m*stride, 8402, -1.f, 1.f), xn = synth_f32(m*kHcDim, 8403, -1.f, 1.f);
        std::vector<float> y(m*kD), ref(y), d(m*64), rd(d), inj(m*kHc), ri(inj);
        std::vector<int8_t> q(m*kD), rq(q);
        std::vector<int32_t> sums(m*64), rs(sums);
        HcUpMixKA ka{addr(w.wq.data()), addr(w.wd.data()), addr(raw.data()), stride == 260 ? addr(inj.data()) : 0,
                     addr(xn.data()), addr(y.data()), addr(q.data()), addr(d.data()), addr(sums.data()), m, stride, kWFmtQ8, 0};
        auto old_y = y, old_d = d, old_inj = inj;
        auto old_q = q;
        auto old_sums = sums;
        auto old = ka;
        old.out_f32 = addr(old_y.data()); old.out_xq = addr(old_q.data()); old.out_xd = addr(old_d.data());
        old.out_xs = addr(old_sums.data()); old.inject = ka.inject ? addr(old_inj.data()) : 0;
        // Sample distant tiles for long chunks, including the injection writer.
        for (int tile : {0, 31, 63}) {
            emu::g_only = tile;
            if (m <= 4) {
                emu::launch(64, 1, 1, 1024, [&] { vj_q4_hc_gate_first_m4(old); });
                emu::launch(64, 1, 1, 1024, [&] { vj_q4_hc_pair4(ka); });
            } else if (m <= 6) {
                emu::launch(64, 1, 1, 1024, [&] { vj_q4_hc_quartet8(old); });
            } else if (m == 8) {
                emu::launch(64, 1, 1, 1024, [&] { vj_q4_hc_quartet8(old); });
                emu::launch(64, 1, 1, 1024, [&] { vj_q4_hc_full8(ka); });
                assert(!std::memcmp(y.data(), old_y.data(), y.size()*sizeof(float)) && q == old_q && sums == old_sums);
                assert(!std::memcmp(d.data(), old_d.data(), d.size()*sizeof(float)) && !std::memcmp(inj.data(), old_inj.data(), inj.size()*sizeof(float)));
                emu::launch(64, 1, 1, 1024, [&] { vj_q4_hc_lanes8(ka); });
            } else {
                emu::launch(64, (m+7)/8, 1, 1024, [&] { vj_q4_hc_raw_first_m8(old); });
                emu::launch(64, (m+7)/8, 1, 1024, [&] { vj_q4_hc_quartet8(ka); });
                assert(!std::memcmp(y.data(), old_y.data(), y.size()*sizeof(float)) && q == old_q && sums == old_sums);
                assert(!std::memcmp(d.data(), old_d.data(), d.size()*sizeof(float)) && !std::memcmp(inj.data(), old_inj.data(), inj.size()*sizeof(float)));
                emu::launch(64, (m+7)/8, 1, 1024, [&] { vj_q4_hc_lanes_batch(ka); });
            }
            if (m <= 6) {
                if (m <= 4) {
                    assert(!std::memcmp(y.data(), old_y.data(), y.size()*sizeof(float)) && q == old_q && sums == old_sums);
                    assert(!std::memcmp(d.data(), old_d.data(), d.size()*sizeof(float)) && !std::memcmp(inj.data(), old_inj.data(), inj.size()*sizeof(float)));
                    for (uint32_t i = 0; i < m; ++i)
                        std::fill_n(y.begin()+i*kD+tile*32, 32, -99.f);
                }
                emu::launch(64, 1, 1, 1024, [&] {
                    switch (m) {
                    case 2: return vj_q4_hc_check2(ka);
                    case 3: return vj_q4_hc_check3(ka);
                    case 4: return vj_q4_hc_check4(ka);
                    case 5: return vj_q4_hc_check5(ka);
                    default: return vj_q4_hc_check6(ka);
                    }
                });
            }
            assert(!std::memcmp(y.data(), old_y.data(), y.size()*sizeof(float)) && q == old_q && sums == old_sums);
            assert(!std::memcmp(d.data(), old_d.data(), d.size()*sizeof(float)) && !std::memcmp(inj.data(), old_inj.data(), inj.size()*sizeof(float)));
            for (uint32_t i = 0; i < m; ++i) {
                HcUpMixKA one{ka.wq, ka.wd, addr(raw.data()+i*stride), ka.inject ? addr(ri.data()+i*kHc) : 0,
                              addr(xn.data()+i*kHcDim), addr(ref.data()+i*kD), addr(rq.data()+i*kD), addr(rd.data()+i*64),
                              addr(rs.data()+i*64), 1, stride, kWFmtQ8, 0};
                emu::launch(64, 1, 1, 256, [&] { vj_q4_hc_up_mix_q8(one); });
            }
        }
        emu::g_only = -1;
        assert(!std::memcmp(y.data(), ref.data(), y.size()*sizeof(float)) && q == rq && sums == rs);
        assert(!std::memcmp(d.data(), rd.data(), d.size()*sizeof(float)) && !std::memcmp(inj.data(), ri.data(), inj.size()*sizeof(float)));
        std::printf("test_emu_hc_streams M=%u: BIT-EXACT PASS\n", m);
    }
}

static void test_emu_hc_and_ple() {
    RefConfig cfg;
    cfg.dense_fmt = kWFmtQ8;
    const uint32_t M = 2;
    auto res_hc_init = synth_f32(M * kHcDim, 2001, -0.5f, 0.5f);
    HcWeights hc;
    hc.has_inject = true;
    hc.norm = synth_f32(kHcDim, 2002, 0.8f, 1.2f);
    hc.down_inject = synth_qmat(kHcLr + kHc, kHcDim, kWFmtQ8, 2003, 0.02f);
    hc.up = synth_qmat(kHcDim, kHcLr, kWFmtQ4, 2004, 0.02f);

    // Reference
    std::vector<float> ref_mix(M * kD), ref_inj(M * kHc), ref_res = res_hc_init;
    auto blk_out = synth_f32(M * kD, 2005, -0.3f, 0.3f);
    for (uint32_t m = 0; m < M; ++m) {
        ref_hc_mix(cfg, hc, res_hc_init.data() + m * kHcDim, ref_mix.data() + m * kD, ref_inj.data() + m * kHc);
        ref_hc_combine(cfg, ref_res.data() + m * kHcDim, blk_out.data() + m * kD, ref_inj.data() + m * kHc);
    }

    // GPU kernels on emu
    std::vector<float> xn(M * kHcDim), raw(M * 260), inj(M * kHc), mix_f32(M * kD), res_gpu = res_hc_init;
    std::vector<int8_t> xq(M * kHcDim), lo_xq(M * kHcLr), mix_xq(M * kD);
    std::vector<float> xd(M * 256), lo_xd(M * 8), mix_xd(M * 64);
    std::vector<int32_t> xs(M * 256), lo_xs(M * 8), mix_xs(M * 64);

    NormQ8KA nka{addr(res_hc_init.data()), addr(hc.norm.data()), addr(xn.data()),
                 addr(xq.data()), addr(xd.data()), addr(xs.data()), M, kHcDim, kD, kHc, kRmsEps, 0};
    emu::launch(kHc, M, 1, 256, [&] { vj_q4_norm_q8(nka); });

    GemvKA dka{addr(hc.down_inject.wq.data()), addr(hc.down_inject.wd.data()),
               addr(xq.data()), addr(xd.data()), addr(xs.data()), addr(raw.data()),
               260, kHcDim, M, kHcDim, 260, kWFmtQ8, 0, 1};
    emu::launch((260 + 3) / 4, (M + 3) / 4, 1, 256, [&] { vj_q4_gemv_m4_q8(dka); });

    HcUpMixKA uka{addr(hc.up.wq.data()), addr(hc.up.wd.data()),
                  addr(raw.data()), addr(inj.data()),
                  addr(xn.data()), addr(mix_f32.data()),
                  addr(mix_xq.data()), addr(mix_xd.data()), addr(mix_xs.data()), M, 260, kWFmtQ4, 0};
    emu::launch(64, (M + 3) / 4, 1, 256, [&] { vj_q4_hc_up_mix_m4_q4(uka); });

    HcCombineKA cka{addr(res_gpu.data()), addr(blk_out.data()), addr(inj.data()),
                    0, 0, 0, 0, 0, M, kRmsEps};
    emu::launch(kHc, M, 1, 256, [&] { vj_q4_hc_combine(cka); });

    const float dm = max_diff(mix_f32, ref_mix);
    const float di = max_diff(inj, ref_inj);
    const float dr = max_diff(res_gpu, ref_res);
    std::printf("test_emu_hc: mix_diff=%.2e inj_diff=%.2e res_diff=%.2e\n", dm, di, dr);
    assert(dm < 2e-4f && di < 1e-4f && dr < 2e-4f);

    // PLE mix test (2 sequential tokens of 1 sequence!)
    PleWeights ple;
    ple.key_proj = synth_qmat(kHcDim, kD, kWFmtQ8, 2101, 0.02f);
    ple.value_proj = synth_qmat(kD, kD, kWFmtQ8, 2102, 0.02f);
    ple.norm_key = synth_f32(kHcDim, 2103, 0.8f, 1.2f);
    ple.norm_query = synth_f32(kHcDim, 2104, 0.8f, 1.2f);
    ple.norm_conv = synth_f32(kHcDim, 2105, 0.8f, 1.2f);
    ple.conv_w = synth_f32(kHcDim * 4, 2106, -0.3f, 0.3f);

    auto ple_emb = synth_f32(M * kD, 2107, -0.5f, 0.5f);
    std::vector<float> key_v(M * kHcDim), val_v(M * kD);
    for (uint32_t m = 0; m < M; ++m) {
        qmat_mv(ple.key_proj, ple_emb.data() + m * kD, key_v.data() + m * kHcDim);
        qmat_mv(ple.value_proj, ple_emb.data() + m * kD, val_v.data() + m * kD);
    }
    std::vector<float> hist_ref(9 * kHcDim, 0.0f), hist_gpu(9 * kHcDim, 0.0f);
    std::vector<float> pres_ref = res_hc_init, pres_gpu = res_hc_init;
    for (uint32_t m = 0; m < M; ++m) {
        ref_ple_block(cfg, ple, ple_emb.data() + m * kD, pres_ref.data() + m * kHcDim, hist_ref);
    }
    std::vector<uint32_t> sids = {0, 0}, starts = {0, M};
    PleMixKA pka{addr(pres_gpu.data()), addr(key_v.data()), addr(val_v.data()),
                 addr(ple.norm_key.data()), addr(ple.norm_query.data()), addr(ple.norm_conv.data()),
                 addr(ple.conv_w.data()), addr(hist_gpu.data()), 0, addr(sids.data()), addr(starts.data()),
                 M, 1, kRmsEps, 0};
    emu::launch(1, 1, 1, 256, [&] { vj_q4_ple_mix(pka); });
    const float dp = max_diff(pres_gpu, pres_ref);
    std::printf("test_emu_ple_mix (2-tok seq): diff=%.2e\n", dp);
    assert(dp < 1e-4f);
}

static void test_emu_lin_attn() {
    // Test 1 sequence with 3 tokens (multi-token chunk) to verify in-register S persistence + Conv1d + L2 + RMSNorm + sigmoid(z) + Q8!
    RefConfig cfg;
    cfg.lin_qk_heads = 2; cfg.lin_v_heads = 4; cfg.lin_head_dim = 128; // smaller head count for fast CPU emu
    const uint32_t M = 3;
    const uint32_t kdim = cfg.lin_qk_heads * 128;
    const uint32_t vdim = cfg.lin_v_heads * 128;
    const uint32_t cdim = 2 * kdim + vdim;

    LayerWeights L;
    L.lin_qkv = synth_qmat(cdim, kD, kWFmtQ8, 3001, 0.02f);
    L.lin_z = synth_qmat(vdim, kD, kWFmtQ8, 3002, 0.02f);
    L.lin_a = synth_qmat(cfg.lin_v_heads, kD, kWFmtQ8, 3003, 0.02f);
    L.lin_b = synth_qmat(cfg.lin_v_heads, kD, kWFmtQ8, 3004, 0.02f);
    L.lin_conv_w = synth_f32(cdim * 4, 3005, -0.3f, 0.3f);
    L.lin_dt_bias = synth_f32(cfg.lin_v_heads, 3006, -0.5f, 0.5f);
    L.lin_ssm_a = synth_f32(cfg.lin_v_heads, 3007, -1.0f, -0.1f);
    L.lin_norm = synth_f32(128, 3008, 0.8f, 1.2f);
    L.lin_out = synth_qmat(kD, vdim, kWFmtQ8, 3009, 0.02f);

    auto xs_in = synth_f32(M * kD, 3010, -0.5f, 0.5f);
    RefState::LinState ls_ref;
    ls_ref.conv.assign(3 * cdim, 0.0f);
    ls_ref.ssm.assign(cfg.lin_v_heads * 128 * 128, 0.0f);

    std::vector<float> ref_out(M * kD);
    for (uint32_t m = 0; m < M; ++m)
        ref_linear_attn(cfg, L, xs_in.data() + m * kD, ls_ref, ref_out.data() + m * kD);

    // GPU path on emu
    std::vector<float> qkv(M * cdim), z(M * vdim), a(M * cfg.lin_v_heads), b(M * cfg.lin_v_heads);
    for (uint32_t m = 0; m < M; ++m) {
        qmat_mv(L.lin_qkv, xs_in.data() + m * kD, qkv.data() + m * cdim);
        qmat_mv(L.lin_z, xs_in.data() + m * kD, z.data() + m * vdim);
        qmat_mv(L.lin_a, xs_in.data() + m * kD, a.data() + m * cfg.lin_v_heads);
        qmat_mv(L.lin_b, xs_in.data() + m * kD, b.data() + m * cfg.lin_v_heads);
    }
    std::vector<float> conv_st(4 * cdim, 0.0f), ssm_st(cfg.lin_v_heads * 128 * 128, 0.0f);
    std::vector<int8_t> oxq(M * vdim);
    std::vector<float> oxd(M * (vdim / 32));
    std::vector<int32_t> oxs(M * (vdim / 32));
    std::vector<uint32_t> sids = {0, 0, 0}, starts = {0, M}, poss = {0, 1, 2};

    LinAttnStepKA ka{addr(qkv.data()), addr(z.data()), addr(a.data()), addr(b.data()),
                     addr(L.lin_conv_w.data()), addr(L.lin_dt_bias.data()), addr(L.lin_ssm_a.data()),
                     addr(L.lin_norm.data()), addr(conv_st.data()), addr(ssm_st.data()),
                     addr(oxq.data()), addr(oxd.data()), addr(oxs.data()),
                     addr(sids.data()), addr(starts.data()), addr(poss.data()), 0, 0, 0, 0, 0,
                     M, cfg.lin_qk_heads, cfg.lin_v_heads, cdim,
                     cdim, vdim, kRmsEps, 1, 0, 0};
    emu::launch(2 * cfg.lin_qk_heads + cfg.lin_v_heads, 1, 1, 128, [&] { vj_q4_lin_conv(ka); });
    emu::launch(32u * cfg.lin_v_heads, 1, 1, 64, [&] { vj_q4_lin_gdn(ka); });
    emu::launch(cfg.lin_v_heads, ka.M, 1, 128, [&] { vj_q4_lin_norm(ka); });

    // Also verify fused vj_q4_lin_conv_gdn_m1 token-by-token matches 3-tok chunk BIT-FOR-BIT!
    std::vector<float> qkv_f(M * cdim);
    for (uint32_t m = 0; m < M; ++m) qmat_mv(L.lin_qkv, xs_in.data() + m * kD, qkv_f.data() + m * cdim);
    std::vector<float> conv_f(4 * cdim, 0.0f), ssm_f(cfg.lin_v_heads * 128 * 128, 0.0f);
    std::vector<int8_t> oxq_f(M * vdim);
    std::vector<float> oxd_f(M * (vdim / 32));
    std::vector<int32_t> oxs_f(M * (vdim / 32));
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t s1 = 0, st1[2] = {0, 1}, p1 = m;
        LinAttnStepKA kf{addr(qkv_f.data() + m * cdim), addr(z.data() + m * vdim),
                         addr(a.data() + m * cfg.lin_v_heads), addr(b.data() + m * cfg.lin_v_heads),
                         addr(L.lin_conv_w.data()), addr(L.lin_dt_bias.data()), addr(L.lin_ssm_a.data()),
                         addr(L.lin_norm.data()), addr(conv_f.data()), addr(ssm_f.data()),
                         addr(oxq_f.data() + m * vdim), addr(oxd_f.data() + m * (vdim / 32)), addr(oxs_f.data() + m * (vdim / 32)),
                         addr(&s1), addr(st1), addr(&p1), 0, 0, 0, 0, 0,
                         1, cfg.lin_qk_heads, cfg.lin_v_heads, cdim, cdim, vdim, kRmsEps, 1, 0, 0};
        auto conv_ref = conv_f, ssm_ref = ssm_f, d_ref = oxd_f;
        auto q_ref = oxq_f;
        auto sums_ref = oxs_f;
        auto kr = kf;
        kr.conv_state = addr(conv_ref.data()); kr.ssm_state = addr(ssm_ref.data());
        kr.out_xq = addr(q_ref.data() + m * vdim);
        kr.out_xd = addr(d_ref.data() + m * (vdim / 32));
        kr.out_xs = addr(sums_ref.data() + m * (vdim / 32));
        emu::launch(cfg.lin_v_heads, 1, 1, 1024, [&] { vj_q4_lin_conv_gdn_m1(kr); });
        emu::launch(cfg.lin_v_heads, 1, 1, 1024, [&] { vj_q4_gdn_stage_gate(kf); });
        assert(q_ref == oxq_f && sums_ref == oxs_f);
        assert(!std::memcmp(d_ref.data(), oxd_f.data(), d_ref.size()*sizeof(float)));
        assert(!std::memcmp(conv_ref.data(), conv_f.data(), conv_ref.size()*sizeof(float)));
        assert(!std::memcmp(ssm_ref.data(), ssm_f.data(), ssm_ref.size()*sizeof(float)));
    }
    assert(oxq_f == oxq && oxs_f == oxs);
    assert(!std::memcmp(oxd_f.data(), oxd.data(), oxd.size() * sizeof(float)));
    assert(!std::memcmp(conv_f.data(), conv_st.data(), conv_st.size() * sizeof(float)));
    assert(!std::memcmp(ssm_f.data(), ssm_st.data(), ssm_st.size() * sizeof(float)));

    std::vector<float> gpu_out(M * kD);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < kD; ++r)
            gpu_out[m * kD + r] = qmat_dot_row(L.lin_out, r, oxq.data() + m * vdim, oxd.data() + m * (vdim / 32), oxs.data() + m * (vdim / 32));

    const float c = cos_sim(gpu_out, ref_out);
    const float d = max_diff(gpu_out, ref_out);
    const float ds = max_diff(ssm_st, ls_ref.ssm);
    std::printf("test_emu_lin_attn (3-tok chunk): cos=%.6f out_diff=%.2e state_diff=%.2e\n", c, d, ds);
    assert(c > 0.99999f && d < 5e-4f && ds < 1e-4f);
}

static void test_dense_split() {
    // Both KV heads, non-monotone sequence ids, all tail lengths and a
    // second iteration of the score grid. Compare to four M=1 launches.
    constexpr uint32_t M = 4, H = 2, N = 260, dim = H*256;
    uint32_t ids[M] = {1, 0, 1, 0}, pos[M] = {0, 17, 258, 259};
    auto q = synth_f32(M*H*512, 9031, -2.f, 2.f);
    auto kv = synth_f32(4*N*512, 9032, -2.f, 2.f);
    std::vector<uint16_t> cache(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) cache[i] = f32_to_f16_bits(kv[i]);
    std::vector<int8_t> codes(M*dim), ref(codes);
    std::vector<int32_t> sums(M*dim/32), rs(sums);
    std::vector<float> d(M*dim/32), rd(d), scores(M*H*kDenseScoreStride);
    FullAttnKA a{addr(q.data()), 0, addr(cache.data()), addr(cache.data()+2*N*512), 0, 0,
                 addr(codes.data()), addr(d.data()), addr(sums.data()), addr(ids), addr(pos), M, H, 7, N, kIdxBudget, 0};
    for (uint32_t t = 0; t < M; ++t) {
        auto one = a;
        one.M = 1; one.q_gate = addr(q.data()+t*H*512);
        one.positions = addr(pos+t); one.seq_ids = addr(ids+t);
        one.out_xq = addr(ref.data()+t*dim); one.out_xd = addr(rd.data()+t*dim/32); one.out_xs = addr(rs.data()+t*dim/32);
        emu::launch(H, 1, 1, 256, [&] { vj_q4_full_attn(one); });
    }
    DenseAttnKA split{a, addr(scores.data())};
    emu::launch(H, M, kDenseScoreGroups, 256, [&] { vj_q4_dense_scores(split); });
    emu::launch(H*4, M, 1, 64, [&] { vj_q4_dense_values(split); });
    assert(!std::memcmp(ref.data(), codes.data(), codes.size()));
    assert(!std::memcmp(rd.data(), d.data(), d.size()*sizeof(float)));
    assert(!std::memcmp(rs.data(), sums.data(), sums.size()*sizeof(int32_t)));
    std::puts("test_dense_split M=4: BIT-EXACT PASS");

    // The kernels for any row count: four rows together = each row alone bit for bit, and the same values as full_attn up to rounding.
    std::vector<float> part(M*H*kAttnParts*256);
    std::vector<uint32_t> done(M*H, 0u);
    std::vector<int8_t> c4(codes.size());
    std::vector<int32_t> s4(sums.size());
    std::vector<float> d4(d.size());
    auto run = [&](FullAttnKA k) {
        AttnSplitKA ka{k, addr(scores.data()), addr(part.data()), addr(done.data())};
        std::fill(scores.begin(), scores.end(), NAN);
        std::fill(part.begin(), part.end(), NAN);
        emu::launch(H, k.M, kDenseScoreGroups, 256, [&] { vj_q4_attn_scores(ka); });
        emu::launch(H, k.M, k.M >= 4u ? kAttnParts / 4u : kAttnParts, 256, [&] {
            if (k.M == 1u) vj_q4_values_first(ka);
            else vj_q4_attn_values(ka);
        });
        for (uint32_t v : done) assert(v == 0u);
    };
    auto clear = [&] { std::fill(codes.begin(), codes.end(), int8_t(99)); std::fill(sums.begin(), sums.end(), -1); std::fill(d.begin(), d.end(), NAN); };
    clear();
    run(a);
    c4 = codes, s4 = sums, d4 = d;
    clear();
    AttnSplitKA paired{a, addr(scores.data()), addr(part.data()), addr(done.data())};
    std::fill(part.begin(), part.end(), NAN);
    emu::launch(H, M, kAttnParts / 4u, 256, [&] { vj_q4_values_pairs(paired); });
    assert(c4 == codes && s4 == sums && !std::memcmp(d4.data(), d.data(), d.size()*sizeof(float)));
    clear();
    std::fill(part.begin(), part.end(), NAN);
    emu::launch(H, M, kAttnParts / 2u, 256, [&] { vj_q4_values_check(paired); });
    assert(c4 == codes && s4 == sums && !std::memcmp(d4.data(), d.data(), d.size()*sizeof(float)));
    clear();
    for (uint32_t t = 0; t < M; ++t) {
        auto one = a;
        one.M = 1; one.q_gate = addr(q.data()+t*H*512);
        one.positions = addr(pos+t); one.seq_ids = addr(ids+t);
        one.out_xq = addr(codes.data()+t*dim); one.out_xd = addr(d.data()+t*dim/32); one.out_xs = addr(sums.data()+t*dim/32);
        run(one);
    }
    assert(c4 == codes && s4 == sums && !std::memcmp(d4.data(), d.data(), d.size()*sizeof(float)));
    float worst = 0.0f, top = 0.0f;
    for (uint32_t i = 0; i < M*dim; ++i) {
        const float x = float(ref[i])*rd[i/32], y = float(codes[i])*d[i/32];
        worst = std::max(worst, std::fabs(x-y)); top = std::max(top, std::fabs(x));
    }
    std::printf("test_attn_split: rows together = rows alone, worst difference to full_attn %.2e of %.2e\n", worst, top);
    assert(worst < 0.01f*top);
    size_t same = 0;
    for (size_t i = 0; i < d.size(); ++i) same += d[i] == rd[i];
    std::printf("  %zu of %zu scales identical to full_attn\n", same, d.size());
}

static void test_emu_full_attn_dense_and_sparse() {
    // Test BOTH dense (pos < 20) AND sparse QSA (pos >= 20 with idx_budget=16 -> 4 blocks)!
    RefConfig cfg;
    cfg.full_q_heads = 16; cfg.full_kv_heads = 2; cfg.full_head_dim = 256;
    cfg.idx_budget = 16; // 4 blocks
    const uint32_t T = 25; // crosses sparse threshold at pos=20!
    const uint32_t max_seq = 32;

    LayerWeights L;
    L.full_q_gate = synth_qmat(16 * 512, kD, kWFmtQ8, 4001, 0.02f);
    L.full_k = synth_qmat(512, kD, kWFmtQ8, 4002, 0.02f);
    L.full_v = synth_qmat(512, kD, kWFmtQ8, 4003, 0.02f);
    L.full_o = synth_qmat(kD, 4096, kWFmtQ8, 4004, 0.02f);
    L.full_q_norm = synth_f32(256, 4005, 0.8f, 1.2f);
    L.full_k_norm = synth_f32(256, 4006, 0.8f, 1.2f);
    L.idx_qk = synth_qmat(640, kD, kWFmtQ8, 4007, 0.05f);
    L.idx_q_norm = synth_f32(128, 4008, 0.8f, 1.2f);
    L.idx_k_norm = synth_f32(128, 4009, 0.8f, 1.2f);

    RefState::FullState fs_ref;
    std::vector<uint16_t> k_cache(max_seq * 512, 0), v_cache(max_seq * 512, 0);
    std::vector<uint16_t> idx_raw(max_seq * 128, 0), idx_pool((max_seq / 4) * 128, 0);
    std::vector<uint32_t> top_b(16, 0);

    for (uint32_t pos = 0; pos < T; ++pos) {
        auto x = synth_f32(kD, 4100 + pos, -0.5f, 0.5f);
        std::vector<float> ref_out(kD);
        ref_full_attn(cfg, L, x.data(), pos, fs_ref, ref_out.data());

        // GPU path
        std::vector<float> qg(16 * 512), k_in(512), v_in(512), iqk(640);
        qmat_mv(L.full_q_gate, x.data(), qg.data());
        qmat_mv(L.full_k, x.data(), k_in.data());
        qmat_mv(L.full_v, x.data(), v_in.data());
        qmat_mv(L.idx_qk, x.data(), iqk.data());

        uint32_t sid = 0, p = pos;
        FullPrepKA pka{addr(qg.data()), addr(k_in.data()), addr(v_in.data()), addr(iqk.data()),
                       addr(L.full_q_norm.data()), addr(L.full_k_norm.data()),
                       addr(L.idx_q_norm.data()), addr(L.idx_k_norm.data()),
                       addr(k_cache.data()), addr(v_cache.data()),
                       addr(idx_raw.data()), addr(idx_pool.data()),
                       addr(&sid), addr(&p), 1, 16, max_seq, kRmsEps};
        emu::launch(16 + 2 + 5, 1, 1, 256, [&] { vj_q4_full_prep(pka); });
        if (pos == 15u) {
            // Last dense block: scoring before the new pooled key exists
            // must agree with the serial order, including all 16 heads.
            std::vector<float> early(16*kDenseScoreStride), serial(early);
            AttnSplitKA ka{};
            ka.attn = {addr(qg.data()), addr(iqk.data()), addr(k_cache.data()), addr(v_cache.data()),
                       addr(idx_pool.data()), addr(top_b.data()), 0, 0, 0, addr(&sid), addr(&p),
                       1, 16, 0, max_seq, cfg.idx_budget, 0};
            ka.scores = addr(early.data());
            emu::launch(16, 1, kDenseScoreGroups, 256, [&] { vj_q4_attn_scores(ka); });
            emu::launch(1, 1, 1, 128, [&] { vj_q4_idx_pool(pka); });
            ka.scores = addr(serial.data());
            emu::launch(16, 1, kDenseScoreGroups, 256, [&] { vj_q4_attn_scores(ka); });
            assert(!std::memcmp(early.data(), serial.data(), serial.size()*sizeof(float)));
        } else emu::launch(1, 1, 1, 128, [&] { vj_q4_idx_pool(pka); });

        // Check dense at pos=18 and sparse at pos=24!
        if (pos == 18 || pos == 24) {
            std::vector<int8_t> oxq(4096);
            std::vector<float> oxd(128);
            std::vector<int32_t> oxs(128);
            FullAttnKA aka{addr(qg.data()), addr(iqk.data()),
                           addr(k_cache.data()), addr(v_cache.data()), addr(idx_pool.data()),
                           addr(top_b.data()), addr(oxq.data()), addr(oxd.data()), addr(oxs.data()),
                           addr(&sid), addr(&p), 1, 16, 0, max_seq, cfg.idx_budget, 0};
            if ((pos + 1) / 4 > cfg.idx_budget / 4) {
                emu::launch(1, 1, 1, 256, [&] { vj_q4_qsa_score(aka); });
            }
            emu::launch(16, 1, 1, 256, [&] { vj_q4_full_attn(aka); });

            std::vector<float> gpu_out(kD);
            for (uint32_t r = 0; r < kD; ++r)
                gpu_out[r] = qmat_dot_row(L.full_o, r, oxq.data(), oxd.data(), oxs.data());

            const float c = cos_sim(gpu_out, ref_out);
            const float d = max_diff(gpu_out, ref_out);
            std::printf("test_emu_full_attn (pos=%u, %s): cos=%.6f diff=%.2e\n",
                        pos, pos == 24 ? "SPARSE" : "DENSE", c, d);
            assert(c > 0.9999f && d < 5e-4f);

            std::vector<float> scores(16 * kDenseScoreStride), part(16 * kAttnParts * 256);
            std::vector<uint32_t> done(16, 0u);
            std::fill(oxq.begin(), oxq.end(), int8_t(99)); std::fill(oxd.begin(), oxd.end(), NAN);
            AttnSplitKA ska{aka, addr(scores.data()), addr(part.data()), addr(done.data())};
            emu::launch(16, 1, kDenseScoreGroups, 256, [&] { vj_q4_attn_scores(ska); });
            const auto ref_scores = scores;
            std::fill(scores.begin(), scores.end(), 0.f);
            emu::launch(16, 1, kDenseScoreGroups, 256, [&] { vj_q4_sparse_scores(ska); });
            assert(!std::memcmp(scores.data(), ref_scores.data(), scores.size()*sizeof(float)));
            emu::launch(16, 1, kAttnParts, 256, [&] { vj_q4_attn_values(ska); });
            for (uint32_t r = 0; r < kD; ++r) gpu_out[r] = qmat_dot_row(L.full_o, r, oxq.data(), oxd.data(), oxs.data());
            const float c2 = cos_sim(gpu_out, ref_out), d2 = max_diff(gpu_out, ref_out);
            std::printf("test_emu_attn_split (pos=%u): cos=%.6f diff=%.2e\n", pos, c2, d2);
            assert(c2 > 0.9999f && d2 < 5e-4f);
            auto ref_q = oxq; auto ref_d = oxd; auto ref_s = oxs;
            std::fill(oxd.begin(), oxd.end(), NAN);
            emu::launch(16, 1, kAttnParts / 4u, 256, [&] { vj_q4_values_pairs(ska); });
            assert(oxq == ref_q && oxs == ref_s && !std::memcmp(oxd.data(), ref_d.data(), oxd.size()*sizeof(float)));
            std::fill(oxd.begin(), oxd.end(), NAN);
            emu::launch(16, 1, kAttnParts / 2u, 256, [&] { vj_q4_values_check(ska); });
            assert(oxq == ref_q && oxs == ref_s && !std::memcmp(oxd.data(), ref_d.data(), oxd.size()*sizeof(float)));
        }
    }
}

// Sparse block choice beyond 12288 tokens, with ties: the best blocks in ascending order.
static void test_emu_qsa_order() {
    const uint32_t max_seq = 20480, budget = 2048, k = budget / 4;
    for (uint32_t pos : {2500u, 20479u}) {
        const uint32_t nb = (pos + 1) / 4, sid = 0;
        auto iq = synth_f32(640, 7301, -0.5f, 0.5f), pf = synth_f32(nb * 128, 7302, -0.5f, 0.5f);
        std::vector<uint16_t> pool(max_seq / 4 * 128, 0);
        for (uint32_t b = 0; b < nb; ++b) for (uint32_t i = 0; i < 128; ++i)
            pool[b * 128 + i] = f32_to_f16_bits(pf[(b % 7 == 3 ? b - 3 : b) * 128 + i]);  // every seventh block equals an earlier one
        std::vector<float> sc(nb);
        for (uint32_t b = 0; b < nb; ++b) {
            float t = 0.f;
            for (uint32_t h = 0; h < 4; ++h) { float d = 0.f; for (uint32_t i = 0; i < 128; ++i) d = fmaf(iq[h * 128 + i], f16_bits_to_f32(pool[b * 128 + i]), d); if (d > 0.f) t += d; }
            sc[b] = t * 0.0883883476f;
        }
        std::vector<uint32_t> want(nb), got(k + 1, 0xABCDu);
        for (uint32_t b = 0; b < nb; ++b) want[b] = b;
        std::stable_sort(want.begin(), want.end(), [&](uint32_t x, uint32_t y) { return sc[x] > sc[y]; });
        want.resize(k); std::sort(want.begin(), want.end());
        FullAttnKA ka{0, addr(iq.data()), 0, 0, addr(pool.data()), addr(got.data()), 0, 0, 0, addr(&sid), addr(&pos), 1, 16, 0, max_seq, budget, 0};
        emu::launch(1, 1, 1, 256, [&] { vj_q4_qsa_score(ka); });
        assert(got[k] == 0xABCDu); got.resize(k); assert(got == want);
        std::vector<float> scratch(kQsaMaxBlocks);
        AttnSplitKA split{ka, 0, addr(scratch.data()), 0};
        std::fill(got.begin(), got.end(), 0xABCDu);
        emu::launch((nb+15)/16, 1, 1, 64, [&] { vj_q4_qsa_blocks(split); });
        assert(!std::memcmp(sc.data(), scratch.data(), nb*sizeof(float)));
        emu::launch(1, 1, 1, 256, [&] { vj_q4_qsa_select(split); });
        assert(got == want);
        std::printf("test_emu_qsa_order (pos=%u, last block %u): EXACT PASS\n", pos, got.back());
    }
    const uint32_t sid[4] = {0, 1, 0, 1}, pos[4] = {31, 2050, 2713, 32767};
    auto iq = synth_f32(4*640, 7311, -0.5f, 0.5f);
    auto pf = synth_f32(2*kQsaMaxBlocks*128, 7312, -0.5f, 0.5f);
    std::vector<uint16_t> pool(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) pool[i] = f32_to_f16_bits(pf[i]);
    std::fill(iq.begin()+3*640, iq.end(), 0.f); // all tied at maximum length
    std::vector<float> scratch(4*kQsaMaxBlocks, -1.f);
    std::vector<uint32_t> old(4*k+1, 0xABCDu), got = old;
    FullAttnKA a{0, addr(iq.data()), 0, 0, addr(pool.data()), addr(old.data()), 0, 0, 0, addr(sid), addr(pos), 4, 16, 0, 32768, budget, 0};
    emu::launch(4, 1, 1, 256, [&] { vj_q4_qsa_score(a); });
    a.top_blocks = addr(got.data());
    AttnSplitKA split{a, 0, addr(scratch.data()), 0};
    emu::launch(kQsaMaxBlocks/16, 4, 1, 64, [&] { vj_q4_qsa_blocks(split); });
    emu::launch(4, 1, 1, 256, [&] { vj_q4_qsa_select(split); });
    assert(got == old && got.back() == 0xABCDu);
    for (uint32_t i = 0; i < k; ++i) assert(got[i] == 0xABCDu && got[k+i] == 0xABCDu && got[3*k+i] == i);
}

static void test_qsa_prefill() {
    constexpr uint32_t M = 32, N = 2176;
    uint32_t sid[M] = {}, pos[M];
    for (uint32_t m = 0; m < M; ++m) pos[m] = 2043 + m;
    auto iq = synth_f32(M*640, 7315, -.5f, .5f);
    auto pf = synth_f32(N/4*128, 7316, -.5f, .5f);
    std::vector<uint16_t> pool(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) pool[i] = f32_to_f16_bits(pf[i]);
    std::vector<float> old(M*kQsaMaxBlocks, -1.f), got = old;
    std::vector<uint32_t> top(M*512, 0xABCDu);
    FullAttnKA a{0, addr(iq.data()), 0, 0, addr(pool.data()), addr(top.data()), 0, 0, 0, addr(sid), addr(pos), M, 1, 0, N, 2048, 0};
    AttnSplitKA ka{a, 0, addr(old.data()), 0};
    emu::launch(N/64, M, 1, 64, [&] { vj_q4_qsa_blocks(ka); });
    emu::launch(M, 1, 1, 256, [&] { vj_q4_qsa_select(ka); });
    const auto ref = top;
    std::fill(top.begin(), top.end(), 0xABCDu);
    ka.partial = addr(got.data());
    emu::launch((N+255)/256, M, 1, 256, [&] { vj_q4_qsa_prefill(ka); });
    emu::launch(M, 1, 1, 256, [&] { vj_q4_qsa_select(ka); });
    assert(!std::memcmp(old.data(), got.data(), got.size()*sizeof(float)) && top == ref);
}

// Exercise complete strided pairs, dense rows and every sparse tail.
static void test_sparse_quartets() {
    constexpr uint32_t M = 4, N = 200, K = 136;
    uint32_t pos[M] = {35, 160, 165, 170}, sid[M] = {};
    auto q = synth_f32(M*512, 7320, -.5f, .5f);
    auto input = synth_f32(N*512, 7321, -.5f, .5f);
    std::vector<uint16_t> kv(N*512);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = f32_to_f16_bits(input[i]);
    std::vector<uint32_t> top(M*K/4), done(M);
    for (uint32_t i = 0; i < top.size(); ++i) top[i] = i%(K/4) + 3;
    std::vector<float> scores(M*kDenseScoreStride), part(M*kAttnParts*256), d(M*8);
    std::vector<int8_t> x(M*256);
    std::vector<int32_t> s(M*8);
    FullAttnKA a{addr(q.data()), 0, addr(kv.data()), addr(kv.data()), 0, addr(top.data()),
                 addr(x.data()), addr(d.data()), addr(s.data()), addr(sid), addr(pos), M, 1, 0, N, K, 0};
    AttnSplitKA ka{a, addr(scores.data()), addr(part.data()), addr(done.data())};
    emu::launch(1, M, kDenseScoreGroups, 256, [&] { vj_q4_attn_scores(ka); });
    emu::launch(1, M, kAttnParts/4, 256, [&] { vj_q4_attn_values(ka); });
    const auto ref_scores = scores, ref_d = d;
    const auto ref_x = x; const auto ref_s = s;
    std::fill(scores.begin(), scores.end(), 0.f);
    std::fill(d.begin(), d.end(), NAN);
    emu::launch(1, M, kDenseScoreGroups, 256, [&] { vj_q4_sparse_scores(ka); });
    emu::launch(1, M, kAttnParts, 256, [&] { vj_q4_sparse_values(ka); });
    assert(!std::memcmp(scores.data(), ref_scores.data(), scores.size()*sizeof(float)));
    assert(x == ref_x && s == ref_s && !std::memcmp(d.data(), ref_d.data(), d.size()*sizeof(float)));
}

static void test_emu_moe_and_lm_head() {
    RefConfig cfg;
    cfg.n_experts = 32; cfg.top_k = 8; cfg.ff_exp = 512; cfg.ff_shared = 512;
    cfg.dense_fmt = kWFmtQ8; cfg.exp_fmt = kWFmtQ4;
    const uint32_t M = 2;

    LayerWeights L;
    L.router_bf16 = synth_bf16(cfg.n_experts * kD, 5001, 0.05f);
    L.sh_gate_w = synth_f32(kD, 5002, -0.05f, 0.05f);
    L.sh_gate_up = synth_qmat(2 * 512, kD, kWFmtQ8, 5003, 0.02f);
    L.sh_down = synth_qmat(kD, 512, kWFmtQ8, 5004, 0.02f);
    std::vector<uint8_t> exp_gu_wq, exp_dn_wq;
    std::vector<uint16_t> exp_gu_wd, exp_dn_wd;
    for (uint32_t e = 0; e < cfg.n_experts; ++e) {
        auto gu = synth_qmat(2 * 512, kD, kWFmtQ4, 5100 + e * 2, 0.02f);
        auto dn = synth_qmat(kD, 512, kWFmtQ4, 5101 + e * 2, 0.02f);
        exp_gu_wq.insert(exp_gu_wq.end(), gu.wq.begin(), gu.wq.end());
        exp_gu_wd.insert(exp_gu_wd.end(), gu.wd.begin(), gu.wd.end());
        exp_dn_wq.insert(exp_dn_wq.end(), dn.wq.begin(), dn.wq.end());
        exp_dn_wd.insert(exp_dn_wd.end(), dn.wd.begin(), dn.wd.end());
        L.exp_gate_up.push_back(std::move(gu));
        L.exp_down.push_back(std::move(dn));
    }

    auto x = synth_f32(M * kD, 5500, -0.5f, 0.5f);
    std::vector<float> ref_out(M * kD);
    for (uint32_t m = 0; m < M; ++m) ref_moe_ffn(cfg, L, x.data() + m * kD, ref_out.data() + m * kD);

    // GPU path
    std::vector<int8_t> xq(M * kD);
    std::vector<float> xd(M * 64);
    std::vector<int32_t> xs(M * 64);
    for (uint32_t m = 0; m < M; ++m) quantize_act(x.data() + m * kD, kD, xq.data() + m * kD, xd.data() + m * 64, xs.data() + m * 64);

    std::vector<float> rlog(M * cfg.n_experts), sh_g(M), top_w(M * 8), gpu_out(M * kD);
    std::vector<uint32_t> top_idx(M * 8);
    RouterLogitsKA rlka{addr(L.router_bf16.data()), addr(L.sh_gate_w.data()), addr(x.data()),
                        addr(rlog.data()), addr(sh_g.data()), M, cfg.n_experts, 0, 0};
    emu::launch(cfg.n_experts + 1, (M + 7) / 8, 1, 256, [&] { vj_q4_router_logits_m8(rlka); });

    RouterTopkKA rtka{addr(rlog.data()), addr(top_idx.data()), addr(top_w.data()), M, cfg.n_experts, 8, 0};
    emu::launch(M, 1, 1, 256, [&] { vj_q4_router_topk(rtka); });

    std::vector<int8_t> hq(M * 9 * 512);
    std::vector<float> hd(M * 9 * 16);
    std::vector<int32_t> hs(M * 9 * 16);
    MoeUpKA uka{addr(exp_gu_wq.data()), addr(exp_gu_wd.data()),
                addr(L.sh_gate_up.wq.data()), addr(L.sh_gate_up.wd.data()),
                addr(xq.data()), addr(xd.data()), addr(xs.data()), addr(top_idx.data()),
                addr(hq.data()), addr(hd.data()), addr(hs.data()), M, 512, kWFmtQ4, kWFmtQ8};
    emu::launch(512 / 32, 9 * M, 1, 256, [&] { vj_q4_moe_up_q4_q8(uka); });

    MoeDownKA dka{addr(exp_dn_wq.data()), addr(exp_dn_wd.data()),
                  addr(L.sh_down.wq.data()), addr(L.sh_down.wd.data()),
                  addr(hq.data()), addr(hd.data()), addr(hs.data()),
                  addr(top_idx.data()), addr(top_w.data()), addr(sh_g.data()),
                  addr(gpu_out.data()), M, 512, kWFmtQ4, kWFmtQ8};
    emu::launch(kD / 16, M, 1, 256, [&] { vj_q4_moe_down_q4_q8(dka); });

    const float cm = cos_sim(gpu_out, ref_out);
    const float dm = max_diff(gpu_out, ref_out);
    std::printf("test_emu_moe (Q4 exp + Q8 sh, M=2): cos=%.6f diff=%.2e\n", cm, dm);
    assert(cm > 0.99999f && dm < 5e-4f);

    // Also test Grouped-by-Expert MoE path (vj_q4_moe_plan + moe_up_grp + moe_dn_grp + moe_reduce) on same M=2 inputs!
    std::vector<MoeTask> tasks(64);
    uint32_t n_tasks = 0;
    std::vector<float> slot_out(M * 9 * kD, 0.0f), grp_out(M * kD, 0.0f);
    MoePlanKA pka{addr(top_idx.data()), addr(tasks.data()), addr(&n_tasks), M, cfg.n_experts, 8, 0};
    emu::launch(1, 1, 1, 256, [&] { vj_q4_moe_plan(pka); });
    MoeGrpUpKA guka{addr(exp_gu_wq.data()), 0, addr(exp_gu_wd.data()),
                    addr(L.sh_gate_up.wq.data()), 0, addr(L.sh_gate_up.wd.data()),
                    addr(xq.data()), addr(xd.data()), addr(xs.data()),
                    addr(tasks.data()), addr(&n_tasks), addr(hq.data()), addr(hd.data()), addr(hs.data()), 512, 0};
    emu::launch(512 / 32, n_tasks, 1, 256, [&] { vj_q4_moe_up_grp_q4_q8(guka); });
    MoeGrpDownKA gdka{addr(exp_dn_wq.data()), 0, addr(exp_dn_wd.data()),
                      addr(L.sh_down.wq.data()), 0, addr(L.sh_down.wd.data()),
                      addr(hq.data()), addr(hd.data()), addr(hs.data()),
                      addr(top_w.data()), addr(sh_g.data()), addr(tasks.data()), addr(&n_tasks),
                      addr(slot_out.data()), 512, 0};
    emu::launch(kD / 16, n_tasks, 1, 256, [&] { vj_q4_moe_dn_grp_q4_q8(gdka); });
    MoeReduceKA grka{addr(slot_out.data()), addr(grp_out.data()), addr(top_w.data()), addr(sh_g.data()), M, 0};
    emu::launch(kD / 64, M, 1, 64, [&] { vj_q4_moe_reduce(grka); });
    const float cg = cos_sim(grp_out, ref_out);
    const float dg = max_diff(grp_out, ref_out);
    std::printf("test_emu_moe_grouped (n_tasks=%u vs %u, M=2): cos=%.6f diff=%.2e\n", n_tasks, 9 * M, cg, dg);
    assert(std::memcmp(grp_out.data(), gpu_out.data(), grp_out.size() * 4u) == 0);  // grouped by expert or not: the same bits
    assert(cg > 0.99999f && dg < 5e-4f);

    // LM Head + 64-WG Argmax test (vocab=1024, M=2)
    const uint32_t V = 1024;
    QMat head = synth_qmat(V, kD, kWFmtQ8, 6001, 0.05f);
    std::vector<float> pv1(M * 64), pv2(M * 64), ov1(M), omarg(M);
    std::vector<uint32_t> pi1(M * 64), oid(M);
    LmHeadKA lka{addr(head.wq.data()), addr(head.wd.data()), addr(xq.data()), addr(xd.data()), addr(xs.data()),
                 addr(pv1.data()), addr(pi1.data()), addr(pv2.data()), 0, M, V, 100, kWFmtQ8};
    emu::launch(64, (M + 3) / 4, 1, 256, [&] { vj_q4_lm_head_m4_q8(lka); });
    ArgmaxFinalKA fka{addr(pv1.data()), addr(pi1.data()), addr(pv2.data()),
                      addr(oid.data()), addr(ov1.data()), addr(omarg.data()), M, 64};
    emu::launch(M, 1, 1, 64, [&] { vj_q4_argmax_final(fka); });

    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> lref(V);
        qmat_mv(head, x.data() + m * kD, lref.data());
        uint32_t best = 0; float b1 = -1e30f, b2 = -1e30f;
        for (uint32_t v = 0; v < V; ++v) {
            if (lref[v] > b1) { b2 = b1; b1 = lref[v]; best = v; }
            else if (lref[v] > b2) b2 = lref[v];
        }
        assert(oid[m] == best + 100);
        assert(std::fabs(ov1[m] - b1) < 1e-4f);
        assert(std::fabs(omarg[m] - (b1 - b2)) < 1e-4f);
    }
    std::printf("test_emu_lm_head_argmax (64-WG, M=2): PASS (exact top-1 & margin)\n");
}

// Exercise the two legal completion orders of independent draft norms.
// Compare the projected rows as well as the quantizer's auxiliary sums.
static void test_draft_stages() {
    constexpr uint32_t rows = 8, n = kD + kHcDim;
    auto x = synth_f32(n, 7241, -1.f, 1.f), w = synth_f32(n, 7242, .5f, 1.5f);
    for (uint32_t dim : {kD, kHcDim}) {
        auto input = synth_f32(2*(dim+32), 7244, -2.f, 2.f);
        std::vector<uint32_t> old(2*dim*2), striped(old.size(), ~0u);
        auto launch = [&](auto& out, bool split) {
            NormQ8KA a{addr(input.data()), addr(w.data()), addr(out.data()), addr(out.data()+2*dim),
                       addr(out.data()+3*dim), addr(out.data()+3*dim+dim/16), 2, dim+32, dim, 1, kRmsEps, 0};
            if (split) emu::launch(dim/256, 2, 1, 256, [&] { vj_q4_draft_norm(a); });
            else emu::launch(1, 2, 1, 256, [&] { vj_q4_norm_q8(a); });
        };
        launch(old, false); launch(striped, true);
        assert(!memcmp(old.data(), striped.data(), (2*dim + dim/2)*4));
        assert(!memcmp(old.data()+3*dim, striped.data()+3*dim, dim/8*4));
    }
    auto mat = synth_qmat(rows, kD, kWFmtQ8, 7243, .03f);
    auto run = [&](bool pair_norm, bool pair_fc) {
        std::vector<int8_t> q(n);
        std::vector<float> d(n/32), y(rows * (1+kHc), NAN);
        std::vector<int32_t> s(n/32);
        auto norm = [&](uint32_t off, uint32_t size) {
            NormQ8KA a{addr(x.data()+off), addr(w.data()+off), 0, addr(q.data()+off),
                       addr(d.data()+off/32), addr(s.data()+off/32), 1, size, size, 1, kRmsEps, 0};
            emu::launch(1, 1, 1, 256, [&] { vj_q4_norm_q8(a); });
        };
        auto project = [&](uint32_t at, uint32_t count) {
            GemvKA a{addr(mat.wq.data()), addr(mat.wd.data()), addr(q.data()+at*kD), addr(d.data()+at*64), 0,
                     addr(y.data()+at*rows), rows, kD, count, kD, rows, kWFmtQ8, 0, 1};
            emu::launch(rows/4, 1, 1, 256, [&] {
                if (count == 1) vj_q4_gemv_m1_q8(a);
                else vj_q4_gemv_m4_q8(a);
            });
        };
        if (pair_norm) norm(kD, kHcDim);
        norm(0, kD);
        if (pair_fc) project(1, kHc);
        project(0, 1);
        if (!pair_norm) norm(kD, kHcDim);
        if (!pair_fc) project(1, kHc);
        return std::make_pair(y, s);
    };
    const auto ref = run(false, false);
    for (bool fc : {false, true}) {
        const auto paired = run(true, fc);
        assert(ref.second == paired.second);
        assert(!std::memcmp(ref.first.data(), paired.first.data(), ref.first.size()*sizeof(float)));
    }
}

// Multi-chat verification: different history banks and accepted lengths,
// permuted sequence ids and irregular row ranges in one launch.
static void test_many_verify() {
    constexpr uint32_t K = 128, V = 2*K, C = 2*K+V, banks = 2*kQ4MaxCheck;
    for (uint32_t n : {4u, 6u}) {
        uint32_t starts[] = {0, 1, 4, 6, 14, 19, 23};
        const uint32_t M = starts[n];
        std::vector<uint32_t> ids(M), pos(M), pend(n);
        for (uint32_t s = 0; s < n; ++s) {
            pend[s] = ((s&1u)<<8) | ((s*3u)&7u);
            for (uint32_t i = starts[s]; i < starts[s+1]; ++i) {
                ids[i] = n-1-s; pos[i] = 9+3*s+i-starts[s];
            }
        }
        auto x = synth_f32(M*C,7330,-.2f,.2f), a = synth_f32(2*M,7331,-1.f,1.f);
        auto b = synth_f32(2*M,7332,-1.f,1.f), dt = synth_f32(2,7333,-.1f,.1f);
        auto decay = synth_f32(2,7334,-1.f,-.1f);
        auto state = synth_f32(n*V*K,7335,-.4f,.4f), pk = synth_f32(n*banks*K,7336,-.1f,.1f);
        auto pv = synth_f32(n*banks*V,7337,-.1f,.1f), gb = synth_f32(n*banks*4,7338,.1f,.8f);
        LinAttnStepKA ka{addr(x.data()),0,addr(a.data()),addr(b.data()),0,addr(dt.data()),addr(decay.data()),0,
            0,addr(state.data()),0,0,0,addr(ids.data()),addr(starts),addr(pos.data()),0,addr(pk.data()),addr(pv.data()),
            addr(gb.data()),addr(pend.data()),M,1,2,C,C,V,kRmsEps,n,1,0};
        auto cw = synth_f32(4*C,7339,-.3f,.3f), hist = synth_f32(n*4*C,7340,-.2f,.2f);
        std::vector<float> snap(n*(3+kQ4MaxCheck)*C,-1.f);
        ka.conv_w = addr(cw.data()); ka.conv_state = addr(hist.data()); ka.conv_snap = addr(snap.data());
        auto h = hist, snapshot = snap;
        auto y = x, rs = state, rk = pk, rv = pv, rg = gb;
        auto old = ka;
        old.qkv = addr(y.data()); old.ssm_state = addr(rs.data()); old.pend_k = addr(rk.data());
        old.pend_v = addr(rv.data()); old.pend_gb = addr(rg.data());
        old.conv_state = addr(h.data()); old.conv_snap = addr(snapshot.data());
        emu::launch(C/128,n,1,128,[&] { vj_q4_lin_conv(old); });
        emu::launch(C/128,n,1,256,[&] { vj_q4_lin_conv_check8(ka); });
        assert(!std::memcmp(y.data(),x.data(),x.size()*4));
        assert(!std::memcmp(hist.data(),h.data(),h.size()*4));
        assert(!std::memcmp(snap.data(),snapshot.data(),snap.size()*4));
        emu::launch(64,n,1,64,[&] { vj_q4_verify_lanes(old); });
        emu::launch(16,n,1,256,[&] { vj_q4_verify_quad(ka); });
        auto equal = [](const auto& a, const auto& b) { return !std::memcmp(a.data(),b.data(),a.size()*sizeof(float)); };
        assert(equal(y,x) && equal(rs,state) && equal(rk,pk) && equal(rv,pv) && equal(rg,gb));
    }
}

static void test_emu_mtp_rollback() {
    test_many_verify();
    // Verify BIT-EXACT GDN + Conv1d + PLE rollback:
    //   Path A (plain): feed [t0, t1, t2_alt] sequentially.
    //   Path B (MTP verify + rollback): verify_mode=1 on [t0, t1, t2_bad, t3_bad] -> rollback(keep=2) -> feed [t2_alt].
    //   Assert Path B output AND final ssm_state / conv_state / ple_conv_hist match Path A to < 1e-6!
    RefConfig cfg;
    cfg.lin_qk_heads = 2; cfg.lin_v_heads = 4; cfg.lin_head_dim = 128;
    const uint32_t kdim = cfg.lin_qk_heads * 128, vdim = cfg.lin_v_heads * 128, cdim = 2 * kdim + vdim;

    auto conv_w = synth_f32(cdim * 4, 7001, -0.3f, 0.3f);
    auto dt_b = synth_f32(cfg.lin_v_heads, 7002, -0.5f, 0.5f);
    auto ssm_a = synth_f32(cfg.lin_v_heads, 7003, -1.0f, -0.1f);
    auto norm = synth_f32(128, 7004, 0.8f, 1.2f);

    // 5 token inputs: t0, t1, t2_bad, t3_bad, t2_alt
    auto qkv_all = synth_f32(5 * cdim, 7010, -0.5f, 0.5f);
    auto z_all = synth_f32(5 * vdim, 7011, -0.5f, 0.5f);
    auto a_all = synth_f32(5 * cfg.lin_v_heads, 7012, -0.5f, 0.5f);
    auto b_all = synth_f32(5 * cfg.lin_v_heads, 7013, -0.5f, 0.5f);

    auto run_lin = [&](const std::vector<uint32_t>& idxs, uint32_t pos0, bool vmode,
                       std::vector<float>& conv_st, std::vector<float>& ssm_st,
                       std::vector<float>& conv_snap, std::vector<float>& pk, std::vector<float>& pv,
                       std::vector<float>& pgb, uint32_t& pend_n,
                       std::vector<int8_t>& oxq, std::vector<float>& oxd, std::vector<int32_t>& oxs) {
        const uint32_t M = uint32_t(idxs.size());
        std::vector<float> qkv(M * cdim), z(M * vdim), aa(M * cfg.lin_v_heads), bb(M * cfg.lin_v_heads);
        std::vector<uint32_t> poss(M);
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t id = idxs[m];
            poss[m] = pos0 + m;
            std::memcpy(qkv.data() + m * cdim, qkv_all.data() + id * cdim, cdim * 4);
            std::memcpy(z.data() + m * vdim, z_all.data() + id * vdim, vdim * 4);
            std::memcpy(aa.data() + m * cfg.lin_v_heads, a_all.data() + id * cfg.lin_v_heads, cfg.lin_v_heads * 4);
            std::memcpy(bb.data() + m * cfg.lin_v_heads, b_all.data() + id * cfg.lin_v_heads, cfg.lin_v_heads * 4);
        }
        oxq.assign(M * vdim, 0); oxd.assign(M * (vdim / 32), 0.0f); oxs.assign(M * (vdim / 32), 0);
        std::vector<uint32_t> sids(M, 0), starts = {0, M};
        LinAttnStepKA ka{addr(qkv.data()), addr(z.data()), addr(aa.data()), addr(bb.data()),
                         addr(conv_w.data()), addr(dt_b.data()), addr(ssm_a.data()), addr(norm.data()),
                         addr(conv_st.data()), addr(ssm_st.data()),
                         addr(oxq.data()), addr(oxd.data()), addr(oxs.data()),
                         addr(sids.data()), addr(starts.data()), addr(poss.data()),
                         addr(conv_snap.data()), addr(pk.data()), addr(pv.data()), addr(pgb.data()), addr(&pend_n),
                         M, cfg.lin_qk_heads, cfg.lin_v_heads, cdim, cdim, vdim, kRmsEps, 1, vmode ? 1u : 0u, 0};
        if (vmode && M <= kQ4MaxCheck) {
            auto inputs = qkv, ring = conv_st, saved = conv_snap;
            auto ref = ka;
            ref.qkv = addr(inputs.data()); ref.conv_state = addr(ring.data()); ref.conv_snap = addr(saved.data());
            emu::launch(2 * cfg.lin_qk_heads + cfg.lin_v_heads, 1, 1, 128, [&] { vj_q4_lin_conv(ref); });
            emu::launch(2 * cfg.lin_qk_heads + cfg.lin_v_heads, 1, 1, M > 4 ? 256 : 512, [&] {
                if (M > 4) vj_q4_lin_conv_check8(ka); else vj_q4_lin_conv_check(ka);
            });
            assert(!std::memcmp(qkv.data(), inputs.data(), inputs.size()*sizeof(float)));
            assert(!std::memcmp(conv_st.data(), ring.data(), ring.size()*sizeof(float)));
            assert(!std::memcmp(conv_snap.data(), saved.data(), saved.size()*sizeof(float)));
        } else emu::launch(2 * cfg.lin_qk_heads + cfg.lin_v_heads, 1, 1, 128, [&] { vj_q4_lin_conv(ka); });
        if (vmode) {
            auto inputs = qkv, state = ssm_st, keys = pk, values = pv, gates = pgb;
            auto ref = ka;
            ref.qkv = addr(inputs.data()); ref.ssm_state = addr(state.data());
            ref.pend_k = addr(keys.data()); ref.pend_v = addr(values.data()); ref.pend_gb = addr(gates.data());
            emu::launch(32u * cfg.lin_v_heads, 1, 1, 64, [&] { vj_q4_lin_gdn_verify(ref); });
            emu::launch(32u * cfg.lin_v_heads, 1, 1, 64, [&] { vj_q4_verify_lanes(ka); });
            assert(!std::memcmp(qkv.data(), inputs.data(), inputs.size()*sizeof(float)));
            assert(!std::memcmp(ssm_st.data(), state.data(), state.size()*sizeof(float)));
            assert(!std::memcmp(pk.data(), keys.data(), keys.size()*sizeof(float)));
            assert(!std::memcmp(pv.data(), values.data(), values.size()*sizeof(float)));
            assert(!std::memcmp(pgb.data(), gates.data(), gates.size()*sizeof(float)));
        } else {
            auto inputs = qkv, state = ssm_st;
            auto ref = ka;
            ref.qkv = addr(inputs.data()); ref.ssm_state = addr(state.data());
            emu::launch(32u * cfg.lin_v_heads, 1, 1, 64, [&] { vj_q4_gdn_gates(ref); });
            emu::launch(32u * cfg.lin_v_heads, 1, 1, 64, [&] { vj_q4_gdn_lanes(ka); });
            assert(!std::memcmp(qkv.data(), inputs.data(), inputs.size()*sizeof(float)));
            assert(!std::memcmp(ssm_st.data(), state.data(), state.size()*sizeof(float)));
        }
        emu::launch(cfg.lin_v_heads, ka.M, 1, 128, [&] { vj_q4_lin_norm(ka); });
        if (!vmode) pend_n = 0;
    };

    // Path A: plain [0, 1, 4] at pos 0, 1, 2
    constexpr uint32_t banks = 2*kQ4MaxCheck, history = 3+kQ4MaxCheck;
    std::vector<float> conv_a(4 * cdim, 0), ssm_a_st(cfg.lin_v_heads * 16384, 0), snap_a(history * cdim, 0);
    std::vector<float> pk_a(banks * kdim, 0), pv_a(banks * vdim, 0), pgb_a(banks * 2 * cfg.lin_v_heads, 0);
    uint32_t pn_a = 0;
    std::vector<int8_t> oxq_a; std::vector<float> oxd_a; std::vector<int32_t> oxs_a;
    run_lin({0, 1}, 0, false, conv_a, ssm_a_st, snap_a, pk_a, pv_a, pgb_a, pn_a, oxq_a, oxd_a, oxs_a);
    run_lin({4}, 2, false, conv_a, ssm_a_st, snap_a, pk_a, pv_a, pgb_a, pn_a, oxq_a, oxd_a, oxs_a);

    // Path B: verify [0, 1, 2, 3] at pos 0..3 -> rollback(keep=2, ring_pos_next=2) -> normal [4] at pos 2
    std::vector<float> conv_b(4 * cdim, 0), ssm_b_st(cfg.lin_v_heads * 16384, 0), snap_b(history * cdim, 0);
    std::vector<float> pk_b(banks * kdim, 0), pv_b(banks * vdim, 0), pgb_b(banks * 2 * cfg.lin_v_heads, 0);
    uint32_t pn_b = 0;
    std::vector<int8_t> oxq_b; std::vector<float> oxd_b; std::vector<int32_t> oxs_b;
    run_lin({0, 1, 2, 3}, 0, true, conv_b, ssm_b_st, snap_b, pk_b, pv_b, pgb_b, pn_b, oxq_b, oxd_b, oxs_b);
    // Rollback keep=2: conv via vj_q4_rollback_conv (4-slot ring!), GDN via pend_n = 1!
    ConvRollbackKA rka{addr(conv_b.data()), addr(snap_b.data()), 0, 2, 3, cdim, 2u, 0u};
    emu::launch((cdim + 255) / 256, 1, 1, 256, [&] { vj_q4_rollback_conv(rka); });
    pn_b = pend_after(pn_b, 2);
    run_lin({4}, 2, false, conv_b, ssm_b_st, snap_b, pk_b, pv_b, pgb_b, pn_b, oxq_b, oxd_b, oxs_b);

    // Compare the 3 active ring history slots [(pos_next+1..3)&3] = slots 0, 1, 2 (pos_next=3 -> slots 0,1,2)
    float d_conv = 0.0f;
    for (uint32_t k = 0; k < 3; ++k) {
        const uint32_t sl = (3u + 1u + k) & 3u;
        for (uint32_t c = 0; c < cdim; ++c)
            d_conv = std::max(d_conv, std::fabs(conv_a[sl * cdim + c] - conv_b[sl * cdim + c]));
    }
    const float d_ssm = max_diff(ssm_a_st, ssm_b_st);
    const float d_oxd = max_diff(oxd_a, oxd_b);
    assert(oxq_a == oxq_b);
    assert(oxs_a == oxs_b);
    assert(d_conv == 0.0f && d_ssm < 1e-6f && d_oxd < 1e-6f);

    std::vector<uint32_t> chunk(32);
    for (uint32_t t = 0; t < chunk.size(); ++t) chunk[t] = t % 5;
    run_lin(chunk, 3, false, conv_a, ssm_a_st, snap_a, pk_a, pv_a, pgb_a, pn_a, oxq_a, oxd_a, oxs_a);

    // Three rounds of drafts in a row: every round replays the last one's rows while it stores its own.
    {
        std::vector<float> sn_dummy(history * cdim), pk_dummy(banks * kdim), pv_dummy(banks * vdim), pg_dummy(banks * 2 * cfg.lin_v_heads);
        std::vector<float> c0(4 * cdim), s0(cfg.lin_v_heads * 16384), sn = sn_dummy, pk = pk_dummy, pv = pv_dummy, pg = pg_dummy;
        std::vector<float> c1 = c0, s1 = s0;
        uint32_t pn = 0;
        std::vector<int8_t> q0, q1; std::vector<float> d0, d1; std::vector<int32_t> x0, x1;
        const std::vector<std::vector<uint32_t>> rounds = {{0, 1, 2, 3}, {4, 3, 1, 0}, {2, 4, 0, 1}};
        const uint32_t keeps[3] = {4, 3, 3};
        uint32_t pos = 0;
        for (int i = 0; i < 3; ++i) {
            run_lin(rounds[i], pos, true, c1, s1, sn, pk, pv, pg, pn, q1, d1, x1);
            for (uint32_t t = 0; t < keeps[i]; ++t) {
                uint32_t none = 0;
                run_lin({rounds[i][t]}, pos + t, false, c0, s0, sn_dummy, pk_dummy, pv_dummy, pg_dummy, none, q0, d0, x0);
                assert(!std::memcmp(q0.data(), q1.data() + size_t(t) * vdim, vdim) && !std::memcmp(d0.data(), d1.data() + size_t(t) * (vdim / 32), vdim / 8));
            }
            if (keeps[i] < 4u) {
                ConvRollbackKA k{addr(c1.data()), addr(sn.data()), 0, keeps[i], 3, cdim, pos + keeps[i], 0u};
                emu::launch((cdim + 255) / 256, 1, 1, 256, [&] { vj_q4_rollback_conv(k); });
            }
            pn = pend_after(pn, keeps[i]);
            pos += keeps[i];
        }
        run_lin({3}, pos, false, c0, s0, sn_dummy, pk_dummy, pv_dummy, pg_dummy, pn_a, q0, d0, x0);
        run_lin({3}, pos, false, c1, s1, sn, pk, pv, pg, pn, q1, d1, x1);
        assert(q0 == q1 && d0 == d1 && x0 == x1 && s0 == s1);
        std::printf("test_emu_mtp_rounds (3 rounds of drafts in a row): BIT-EXACT PASS\n");

        // Alternate banks, replaying up to seven accepted rows into another check.
        ++pos;
        const std::vector<uint32_t> check{4,1,2,3,0,1,4,2};
        for (uint32_t keep = kQ4MaxCheck; keep; --keep) {
            run_lin(check, pos, true, c1, s1, sn, pk, pv, pg, pn, q1, d1, x1);
            for (uint32_t t = 0; t < keep; ++t) {
                run_lin({check[t]}, pos+t, false, c0, s0, sn_dummy, pk_dummy, pv_dummy, pg_dummy, pn_a, q0, d0, x0);
                assert(!std::memcmp(q0.data(), q1.data()+t*vdim, vdim));
                assert(!std::memcmp(d0.data(), d1.data()+t*vdim/32, vdim/8));
                assert(!std::memcmp(x0.data(), x1.data()+t*vdim/32, vdim/8));
            }
            pos += keep;
            if (keep < check.size()) {
                ConvRollbackKA k{addr(c1.data()), addr(sn.data()), 0, keep, 3, cdim, pos, 0};
                emu::launch(cdim/256, 1, 1, 256, [&] { vj_q4_rollback_conv(k); });
            }
            pn = pend_after(pn, keep);
            // Materialize the lazy state on copies with the same next token.
            auto ca = c0, cb = c1, sa = s0, sb = s1;
            auto replay = pn;
            run_lin({3}, pos, false, ca, sa, sn_dummy, pk_dummy, pv_dummy, pg_dummy, pn_a, q0, d0, x0);
            run_lin({3}, pos, false, cb, sb, sn, pk, pv, pg, replay, q1, d1, x1);
            assert(!std::memcmp(ca.data(), cb.data(), ca.size()*sizeof(float)));
            assert(!std::memcmp(sa.data(), sb.data(), sa.size()*sizeof(float)));
            assert(q0 == q1 && d0 == d1 && x0 == x1);
        }
        for (uint32_t m : {5u, 6u, 7u}) {
            const std::vector<uint32_t> tail(check.begin(), check.begin()+m);
            run_lin(tail, pos, true, c1, s1, sn, pk, pv, pg, pn, q1, d1, x1);
            pn = pend_after(pn, m);
            pos += m;
        }
        std::printf("test_emu_mtp_check8 keep=1..8: BIT-EXACT PASS\n");
    }

    // PLE rollback check: verify 4 tokens -> rollback(keep=2) -> matches plain 2-token hist bit-for-bit!
    auto nk = synth_f32(kHcDim, 7101, 0.8f, 1.2f), nq = synth_f32(kHcDim, 7102, 0.8f, 1.2f);
    auto nc = synth_f32(kHcDim, 7103, 0.8f, 1.2f), pcw = synth_f32(kHcDim * 4, 7104, -0.3f, 0.3f);
    auto pkey = synth_f32(4 * kHcDim, 7105, -0.5f, 0.5f), pval = synth_f32(4 * kD, 7106, -0.5f, 0.5f);
    auto pres_a = synth_f32(4 * kHcDim, 7107, -0.5f, 0.5f), pres_b = pres_a;
    std::vector<float> hist_a(9 * kHcDim, 0.0f), hist_b(9 * kHcDim, 0.0f), psnap((kPleConvHist+kQ4MaxCheck) * kHcDim, 0.0f);
    std::vector<uint32_t> s2 = {0, 0}, st2 = {0, 2}, s4 = {0, 0, 0, 0}, st4 = {0, 4};
    PleMixKA pka_a{addr(pres_a.data()), addr(pkey.data()), addr(pval.data()),
                   addr(nk.data()), addr(nq.data()), addr(nc.data()), addr(pcw.data()),
                   addr(hist_a.data()), 0, addr(s2.data()), addr(st2.data()), 2, 1, kRmsEps, 0};
    emu::launch(1, 1, 1, 256, [&] { vj_q4_ple_mix(pka_a); });
    PleMixKA pka_b{addr(pres_b.data()), addr(pkey.data()), addr(pval.data()),
                   addr(nk.data()), addr(nq.data()), addr(nc.data()), addr(pcw.data()),
                   addr(hist_b.data()), addr(psnap.data()), addr(s4.data()), addr(st4.data()), 4, 1, kRmsEps, 1};
    emu::launch(1, 1, 1, 256, [&] { vj_q4_ple_mix(pka_b); });
    // Compare every write, including nonzero history and the verify snapshot.
    for (uint32_t m : {1u, 4u, kQ4MaxCheck, 32u}) {
        const uint32_t ns = m == 32 ? 2 : 1;
        uint32_t starts[] = {0, ns == 2 ? 11u : m, m};
        std::vector<uint32_t> ids(m);
        if (ns == 2) std::fill_n(ids.begin(), starts[1], 1u);
        auto key = synth_f32(m*kHcDim, 7111, -.5f, .5f), val = synth_f32(m*kD, 7112, -.5f, .5f);
        auto res = synth_f32(m*kHcDim, 7113, -.5f, .5f), fast_res = res;
        auto hist = synth_f32(ns*9*kHcDim, 7114, -.5f, .5f), fast_hist = hist;
        std::vector<float> snap(ns*(kPleConvHist+kQ4MaxCheck)*kHcDim), fast_snap = snap, gates(m*kHc*2);
        PleMixKA ref{addr(res.data()), addr(key.data()), addr(val.data()), addr(nk.data()), addr(nq.data()),
                     addr(nc.data()), addr(pcw.data()), addr(hist.data()), addr(snap.data()), addr(ids.data()),
                     addr(starts), m, ns, kRmsEps, m == 4 || m == kQ4MaxCheck};
        PleSplitKA fast{ref, addr(gates.data())};
        fast.mix.res_hc = addr(fast_res.data()); fast.mix.conv_hist = addr(fast_hist.data());
        fast.mix.conv_snap = addr(fast_snap.data());
        auto one_res = res, one_hist = hist;
        std::vector<std::vector<float>> prefixes;
        uint32_t one_bounds[] = {0, 1};
        for (uint32_t t = 0; t < m; ++t) {
            auto one = ref;
            one.M = one.n_seqs = 1; one.verify_mode = 0; one.conv_snap = 0;
            one.seq_ids = addr(ids.data()+t); one.seq_starts = addr(one_bounds);
            one.key = addr(key.data()+t*kHcDim); one.val = addr(val.data()+t*kD);
            one.res_hc = addr(one_res.data()+t*kHcDim); one.conv_hist = addr(one_hist.data());
            emu::launch(1, 1, 1, 256, [&] { vj_q4_ple_mix(one); });
            if (m == kQ4MaxCheck) prefixes.push_back(one_hist);
        }
        emu::launch(ns, 1, 1, 256, [&] { vj_q4_ple_mix(ref); });
        emu::launch(kHc, m, 1, 256, [&] { vj_q4_ple_gate(fast); });
        emu::launch(kHcDim/128, ns, 1, 128, [&] { vj_q4_ple_conv(fast); });
        assert(!std::memcmp(one_res.data(), fast_res.data(), res.size()*sizeof(float)));
        assert(!std::memcmp(one_hist.data(), fast_hist.data(), hist.size()*sizeof(float)));
        assert(!std::memcmp(res.data(), fast_res.data(), res.size()*sizeof(float)));
        assert(!std::memcmp(hist.data(), fast_hist.data(), hist.size()*sizeof(float)));
        assert(!std::memcmp(snap.data(), fast_snap.data(), snap.size()*sizeof(float)));
        for (uint32_t keep = 1; keep <= prefixes.size(); ++keep) {
            auto restored = fast_hist;
            ConvRollbackKA k{addr(restored.data()), addr(fast_snap.data()), 0, keep, kPleConvHist, kHcDim, 0xFFFFFFFFu, 0};
            emu::launch(kHcDim/256, 1, 1, 256, [&] { vj_q4_rollback_conv(k); });
            assert(!std::memcmp(restored.data(), prefixes[keep-1].data(), restored.size()*sizeof(float)));
        }
        std::printf("test_emu_ple_split M=%u: BIT-EXACT PASS\n", m);
    }
    ConvRollbackKA prka{addr(hist_b.data()), addr(psnap.data()), 0, 2, kPleConvHist, kHcDim, 0xFFFFFFFFu, 0u};
    emu::launch(kHcDim / 256, 1, 1, 256, [&] { vj_q4_rollback_conv(prka); });
    const float d_ple = max_diff(hist_a, hist_b);
    assert(d_ple == 0.0f);

    std::printf("test_emu_mtp_rollback (GDN+Conv+PLE keep=2/4): BIT-EXACT PASS (conv=%.1e ssm=%.1e ple=%.1e)\n",
                d_conv, d_ssm, d_ple);
}

// The router that picks its experts with all threads together, against a scan from expert 0 upwards; with ties.
static void test_emu_router_fused() {
    const uint32_t E = 256u, K = 8u;
    for (int round = 0; round < 6; ++round) {
        auto x = synth_f32(kD, 8100 + round, -1.0f, 1.0f), w = synth_f32(size_t(E) * kD, 8200 + round, -0.1f, 0.1f), sg = synth_f32(kD, 8300 + round, -0.1f, 0.1f);
        if (round == 1) std::fill(w.begin(), w.end(), 0.0f);                                                       // all equal: experts 0..7
        if (round == 2) for (uint32_t e : {70u, 71u, 130u, 255u}) std::memcpy(&w[size_t(e) * kD], &w[size_t(9) * kD], kD * 4u);  // equal rows in and across waves
        if (round == 3) for (float& v : x) v *= 40.0f;                                                             // most probabilities underflow
        std::vector<float> logits(E, 0), gate(1, 0), top_w(K, 0);
        std::vector<uint32_t> idx(K, 0), cnt(16, 0);
        RouterFusedKA ka{};
        ka.x = addr(x.data()); ka.w_router = addr(w.data()); ka.w_sh_gate = addr(sg.data()); ka.logits = addr(logits.data()); ka.sh_gate = addr(gate.data());
        ka.top_idx = addr(idx.data()); ka.top_w = addr(top_w.data()); ka.done_cnt = addr(cnt.data());
        ka.n_experts = E; ka.top_k = K; ka.is_f32 = 1u;
        emu::launch(E + 1u, 1, 1, 256, [&] { vj_q4_router_fused_m1(ka); });
        const auto lg_ref = logits, gate_ref = gate, w_ref = top_w;
        const auto idx_ref = idx;
        for (bool pair : {false, true}) {
            std::fill(logits.begin(), logits.end(), NAN);
            std::fill(top_w.begin(), top_w.end(), NAN);
            std::fill(idx.begin(), idx.end(), E);
            gate[0] = NAN;
            if (pair) emu::launch((E+2u)/2u, 1, 1, 512, [&] { vj_q4_router_pair(ka); });
            else emu::launch(E+1u, 1, 1, 256, [&] { vj_q4_router_wave(ka); });
            assert(!std::memcmp(lg_ref.data(), logits.data(), E*sizeof(float)));
            assert(!std::memcmp(w_ref.data(), top_w.data(), K*sizeof(float)));
            assert(gate_ref == gate && idx_ref == idx && !cnt[0]);
        }
        std::vector<float> p(E);
        const float mx = *std::max_element(logits.begin(), logits.end());
        double se = 0;
        for (uint32_t e = 0; e < E; ++e) p[e] = std::exp(logits[e] - mx), se += p[e];
        float want[8], sum = 0;
        uint32_t wi[8];
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t b = 0; float bv = -1.0f;
            for (uint32_t e = 0; e < E; ++e) if (p[e] > bv) bv = p[e], b = e;
            wi[k] = b, want[k] = bv, sum += bv, p[b] = -2.0f;
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (idx[k] != wi[k] || std::fabs(top_w[k] - want[k] / sum) > 1e-5f) { std::printf("router round %d place %u: expert %u weight %g, expected %u %g\n", round, k, idx[k], top_w[k], wi[k], want[k] / sum); std::exit(1); }
        }
        assert(cnt[0] == 0u);
        constexpr uint32_t rows = 11u;
        std::vector<float> xb, lb(rows * E, 0), gb(rows, 0);
        for (uint32_t k = 0; k < rows; ++k) xb.insert(xb.end(), x.begin(), x.end());
        RouterLogitsKA rl{addr(w.data()), addr(sg.data()), addr(xb.data()), addr(lb.data()), addr(gb.data()), rows, E, 1u, 0u};
        emu::launch(E + 1u, 2, 1, 256, [&] { vj_q4_router_logits_m8(rl); });
        const auto old_logits = lb, old_gate = gb;
        std::fill(lb.begin(), lb.end(), NAN);
        std::fill(gb.begin(), gb.end(), NAN);
        emu::launch(E/2u + 1u, 2, 1, 256, [&] { vj_q4_router_logits_pair8(rl); });
        assert(!std::memcmp(lb.data(), old_logits.data(), lb.size()*sizeof(float)));
        assert(!std::memcmp(gb.data(), old_gate.data(), gb.size()*sizeof(float)));
        std::fill(lb.begin(), lb.end(), NAN);
        std::fill(gb.begin(), gb.end(), NAN);
        emu::launch(E/2u + 1u, 2, 1, 256, [&] { vj_q4_router_logits_fold(rl); });
        assert(!std::memcmp(lb.data(), old_logits.data(), lb.size()*sizeof(float)));
        assert(!std::memcmp(gb.data(), old_gate.data(), gb.size()*sizeof(float)));
        for (uint32_t k = 0; k < rows; ++k) {
            assert(!std::memcmp(lb.data() + k * E, logits.data(), E * sizeof(float)));
            assert(!std::memcmp(gb.data() + k, gate.data(), sizeof(float)));
        }
        std::vector<float> two(logits), w2(2 * K, 0);
        two.insert(two.end(), logits.begin(), logits.end());
        std::vector<uint32_t> i2(2 * K, 0);
        RouterTopkKA tk{addr(two.data()), addr(i2.data()), addr(w2.data()), 2u, E, K, 0};
        emu::launch(2, 1, 1, 256, [&] { vj_q4_router_topk(tk); });
        for (uint32_t k = 0; k < 2 * K; ++k)
            if (i2[k] != idx[k % K] || w2[k] != top_w[k % K]) { std::printf("router round %d: several rows choose differently at %u\n", round, k); std::exit(1); }
        // Fused M=1..4 router: bit-for-bit identical to vj_q4_router_fused_m1 on every row (F32)!
        for (uint32_t m4 : {1u, 2u, 3u, 4u}) {
            if (m4 == 2 && round != 0) continue;
            std::vector<float> xm(size_t(m4) * kD), lm(size_t(m4) * E, 0), gm(m4, 0), wm(size_t(m4) * K, 0);
            std::vector<uint32_t> im(size_t(m4) * K, 0), cm(16, 0);
            for (uint32_t r = 0; r < m4; ++r) std::memcpy(xm.data() + size_t(r) * kD, x.data(), kD * 4u);
            RouterFusedKA fm{addr(w.data()), addr(sg.data()), addr(xm.data()), addr(lm.data()), addr(gm.data()),
                             addr(im.data()), addr(wm.data()), addr(cm.data()), E, K, 1u, m4};
            emu::launch(E + 1u, 1, 1, 256, [&] { vj_q4_router_check(fm); });
            std::vector<MoeTask> old(33), joined(33);
            uint32_t nold = 0, njoined = 0;
            MoePlanKA plan{fm.top_idx, addr(old.data()), addr(&nold), m4, E, K, 0};
            emu::launch(1, 1, 1, 256, [&] { vj_q4_moe_plan(plan); });
            RouterPlanKA both{fm, addr(joined.data()), addr(&njoined)};
            emu::launch(E + 1u, 1, 1, 256, [&] { vj_q4_router_plan(both); });
            assert(nold == njoined && nold <= 33);
            // Atomic task order is unspecified. Compare complete records by expert.
            auto by_id = [](const MoeTask& a, const MoeTask& b) { return a.expert_id < b.expert_id; };
            std::sort(old.begin(), old.begin()+nold, by_id);
            std::sort(joined.begin(), joined.begin()+njoined, by_id);
            assert(!std::memcmp(old.data(), joined.data(), nold*sizeof(MoeTask)));
            std::fill(im.begin(), im.end(), ~0u);
            std::fill(wm.begin(), wm.end(), NAN);
            std::fill(joined.begin(), joined.end(), MoeTask{});
            njoined = 0;
            emu::launch(E + 1u, 1, 1, 256, [&] { vj_q4_router_packed(both); });
            if (m4 == 2 || m4 == 4) {
                assert(njoined == nold);
                std::sort(joined.begin(), joined.begin()+njoined, by_id);
                assert(!std::memcmp(old.data(), joined.data(), nold*sizeof(MoeTask)));
                const auto packed = lm, packed_w = wm, packed_g = gm;
                const auto packed_i = im;
                std::fill(lm.begin(), lm.end(), NAN);
                std::fill(gm.begin(), gm.end(), NAN);
                std::fill(wm.begin(), wm.end(), NAN);
                std::fill(im.begin(), im.end(), ~0u);
                std::fill(joined.begin(), joined.end(), MoeTask{});
                njoined = 0;
                emu::launch(E/2 + 1u, 1, 1, 256, [&] { vj_q4_router_dual(both); });
                assert(!memcmp(packed.data(),lm.data(),lm.size()*4) && packed_i == im);
                assert(!memcmp(packed_w.data(),wm.data(),wm.size()*4) && !memcmp(packed_g.data(),gm.data(),gm.size()*4));
            }
            assert(njoined == nold);
            std::sort(joined.begin(), joined.begin()+njoined, by_id);
            assert(!std::memcmp(old.data(), joined.data(), nold*sizeof(MoeTask)));
            assert(cm[0] == 0u);
            for (uint32_t r = 0; r < m4; ++r) {
                assert(!std::memcmp(lm.data() + size_t(r) * E, logits.data(), E * sizeof(float)));
                assert(!std::memcmp(&gm[r], &gate[0], sizeof(float)));
                assert(!std::memcmp(im.data() + size_t(r) * K, idx.data(), K * sizeof(uint32_t)));
                assert(!std::memcmp(wm.data() + size_t(r) * K, top_w.data(), K * sizeof(float)));
            }
        }
    }
    // A repeated row forces experts to span both packed tasks; distinct
    // rows exercise partially filled tasks and both weight formats.
    for (uint32_t m : {5u, 6u, 7u, 8u}) {
        auto x = synth_f32(m*kD, 8421, -1.f, 1.f);
        if (m == 8) for (uint32_t i = 1; i < m; ++i) std::copy_n(x.data(), kD, x.data()+i*kD);
        auto wf = synth_f32(E*kD, 8422, -.1f, .1f), sg = synth_f32(kD, 8423, -.1f, .1f);
        auto wb = synth_bf16(E*kD, 8424, .1f);
        std::vector<float> logits(m*E), gates(m), weights(m*K);
        std::vector<uint32_t> ids(m*K);
        uint32_t done = 0, n = 0, nr = 0;
        const bool fp = m%2 == 0;
        const auto w = fp ? addr(wf.data()) : addr(wb.data());
        for (uint32_t i = 0; i < m; ++i) {
            RouterFusedKA one{w, addr(sg.data()), addr(x.data()+i*kD), addr(logits.data()+i*E), addr(gates.data()+i),
                              addr(ids.data()+i*K), addr(weights.data()+i*K), addr(&done), E, K, fp, 1};
            emu::launch(E+1, 1, 1, 256, [&] { vj_q4_router_fused_m1(one); });
        }
        std::vector<MoeTask> ref(66), tasks(66);
        MoePlanKA plan{addr(ids.data()), addr(ref.data()), addr(&nr), m, E, K, 0};
        emu::launch(1, 1, 1, 256, [&] { vj_q4_moe_plan(plan); });
        std::vector<float> l(m*E), g(m), wt(m*K);
        std::vector<uint32_t> idx(m*K);
        RouterPlanKA both{{w, addr(sg.data()), addr(x.data()), addr(l.data()), addr(g.data()), addr(idx.data()),
                           addr(wt.data()), addr(&done), E, K, fp, m}, addr(tasks.data()), addr(&n)};
        for (bool paired : {false,true}) {
            std::fill(l.begin(), l.end(), NAN);
            std::fill(g.begin(), g.end(), NAN);
            std::fill(idx.begin(), idx.end(), ~0u);
            std::fill(wt.begin(), wt.end(), NAN);
            std::fill(tasks.begin(), tasks.end(), MoeTask{});
            n = 0;
            if (paired) emu::launch(E+1, 1, 1, 512, [&] { vj_q4_router_rows8(both); });
            else emu::launch(E+1, 1, 1, 512, [&] { vj_q4_router_packed8(both); });
            assert(!done && nr == n && ids == idx);
            assert(!std::memcmp(l.data(), logits.data(), l.size()*sizeof(float)));
            assert(!std::memcmp(g.data(), gates.data(), g.size()*sizeof(float)));
            assert(!std::memcmp(wt.data(), weights.data(), wt.size()*sizeof(float)));
            auto order = [](const MoeTask& a, const MoeTask& b) {
                return a.expert_id == b.expert_id ? a.m[0] < b.m[0] : a.expert_id < b.expert_id;
            };
            std::sort(ref.begin(), ref.begin()+n, order);
            std::sort(tasks.begin(), tasks.begin()+n, order);
            assert(!std::memcmp(ref.data(), tasks.data(), n*sizeof(MoeTask)));
        }
    }
    for (uint32_t m : {15u, 24u, 31u}) {
        constexpr uint32_t experts = 8;
        auto x = synth_f32(m*kD, 3801, -1.f, 1.f);
        auto w = synth_f32(experts*kD,3802,-.3f,.3f), shared = synth_f32(kD,3803,-.3f,.3f);
        std::vector<float> logits(m*experts), gate(m);
        RouterLogitsKA a{addr(w.data()),addr(shared.data()),addr(x.data()),addr(logits.data()),addr(gate.data()),m,experts,1,0};
        emu::launch(5,(m+7)/8,1,256,[&] { vj_q4_router_logits_pair8(a); });
        const auto ref = logits, rg = gate;
        std::fill(logits.begin(),logits.end(),NAN);
        std::fill(gate.begin(),gate.end(),NAN);
        emu::launch(5,(m+7)/8,1,256,[&] { vj_q4_router_logits_fold(a); });
        assert(!std::memcmp(logits.data(),ref.data(),ref.size()*4) && !std::memcmp(gate.data(),rg.data(),rg.size()*4));
    }
    // Also test BF16 + distinct rows (M=4) bit-exact vs vj_q4_router_fused_m1!
    {
        auto wbf = synth_bf16(size_t(E) * kD, 8350, 0.1f);
        auto sg = synth_f32(kD, 8351, -0.1f, 0.1f);
        auto x4 = synth_f32(4u * kD, 8352, -1.0f, 1.0f);
        std::vector<float> l1(4u * E, 0), g1(4u, 0), w1(4u * K, 0);
        std::vector<uint32_t> i1(4u * K, 0), c1(16, 0);
        for (uint32_t r = 0; r < 4u; ++r) {
            RouterFusedKA k1{addr(wbf.data()), addr(sg.data()), addr(x4.data() + size_t(r) * kD),
                             addr(l1.data() + size_t(r) * E), addr(g1.data() + r),
                             addr(i1.data() + size_t(r) * K), addr(w1.data() + size_t(r) * K),
                             addr(c1.data()), E, K, 0u, 1u};
            emu::launch((E+2u)/2u, 1, 1, 512, [&] { vj_q4_router_pair(k1); });
        }
        std::vector<float> l4(4u * E, 0), g4(4u, 0), w4(4u * K, 0);
        std::vector<uint32_t> i4(4u * K, 0), c4(16, 0);
        RouterFusedKA k4{addr(wbf.data()), addr(sg.data()), addr(x4.data()),
                         addr(l4.data()), addr(g4.data()), addr(i4.data()), addr(w4.data()),
                         addr(c4.data()), E, K, 0u, 4u};
        emu::launch(E + 1u, 1, 1, 256, [&] { vj_q4_router_check(k4); });
        assert(c4[0] == 0u);
        assert(!std::memcmp(l1.data(), l4.data(), l1.size() * sizeof(float)));
        assert(!std::memcmp(g1.data(), g4.data(), g1.size() * sizeof(float)));
        assert(!std::memcmp(i1.data(), i4.data(), i1.size() * sizeof(uint32_t)));
        assert(!std::memcmp(w1.data(), w4.data(), w1.size() * sizeof(float)));
    }
    std::printf("test_emu_router_fused (ties, underflow, fused_m4 F32/BF16): BIT-EXACT PASS\n");
}

// Several input rows in one launch give the bits of one launch per row.
static void test_emu_mix_down_rows(uint32_t M, uint32_t C = kHcDim) {
    const uint32_t R = 11u, nb = C / 32u;
    auto x = synth_f32(size_t(M) * C, 8400, -1.0f, 1.0f), s = synth_f32(size_t(R) * nb, 8500, 0.001f, 0.01f), wf = synth_f32(size_t(R) * C, 8600, -127.0f, 127.0f);
    std::vector<int8_t> wq(size_t(R) * C), xq(size_t(M) * C);
    std::vector<uint16_t> wd(size_t(R) * nb);
    std::vector<float> xd(size_t(M) * nb), one(size_t(M) * R, 0), many(size_t(M) * R, 0);
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = int8_t(wf[i]);
    for (size_t i = 0; i < xq.size(); ++i) xq[i] = int8_t(x[i] * 127.0f);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = f32_to_f16_bits(s[i]);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = 0.001f + 0.0001f * float(i % 97u);
    GemvKA k{};
    k.wq = addr(wq.data()); k.wd = addr(wd.data()); k.rows = R; k.cols = C; k.x_stride = C; k.y_stride = R; k.fmt = kWFmtQ8; k.rg = 1u;
    for (uint32_t m = 0; m < M; ++m) {
        GemvKA o = k;
        o.M = 1u; o.xq = addr(xq.data() + size_t(m) * C); o.xd = addr(xd.data() + size_t(m) * nb); o.y = addr(one.data() + size_t(m) * R);
        emu::launch(R, 1, 1, 256, [&] { vj_q4_gemv_m1_q8_4w(o); });
        if (!m && C == 8192u) {
            o.y = addr(many.data());
            emu::launch((R+1)/2, 1, 1, 512, [&] { vj_q4_hc_down_tile1(o); });
            assert(!std::memcmp(one.data(), many.data(), R*sizeof(float)));
            std::fill(many.begin(), many.end(), NAN);
            emu::launch((R+1)/2, 1, 1, 512, [&] { vj_q4_hc_down_stripe(o); });
            assert(!std::memcmp(one.data(), many.data(), R*sizeof(float)));
            std::fill(many.begin(), many.end(), 0.f);
        }
    }
    k.M = M; k.xq = addr(xq.data()); k.xd = addr(xd.data()); k.y = addr(many.data());
    const bool tile = C == 8192u && M <= 2u;
    emu::launch(tile ? (R + 3u) / 4u : R, (M + 3u) / 4u, 1, tile ? 1024 : 256,
                [&] { if (tile) vj_q4_hc_down_tile4(k); else vj_q4_gemv_m4_q8_4w(k); });
    if (std::memcmp(one.data(), many.data(), one.size() * 4u)) { std::printf("mix down: several rows differ from one row\n"); std::exit(1); }
    if (C != 8192u) return;
    if (M == 3 || M == 5 || M == 6) {
        std::fill(many.begin(), many.end(), NAN);
        emu::launch((R+3)/4, 1, 1, 1024, [&] {
            if (M == 3) vj_q4_down_three(k);
            else if (M == 5) vj_q4_down_five(k);
            else vj_q4_down_six(k);
        });
        assert(!std::memcmp(one.data(), many.data(), many.size()*sizeof(float)));
    }
    if (M == 3 || M == 4) {
        const auto old_check = many;
        std::fill(many.begin(), many.end(), NAN);
        emu::launch((R+3)/4, 1, 1, 1024, [&] { vj_q4_hc_down_quad4(k); });
        assert(!std::memcmp(old_check.data(), many.data(), many.size()*sizeof(float)));
    }
    std::fill(many.begin(), many.end(), 0.f);
    emu::launch((R+3)/4, (M+7)/8, 1, 1024, [&] { vj_q4_hc_down_tile8(k); });
    const auto old = many;
    std::fill(many.begin(), many.end(), NAN);
    emu::launch((R+3)/4, (M+7)/8, 1, 1024, [&] { vj_q4_hc_down_quad8(k); });
    assert(!std::memcmp(old.data(), many.data(), old.size()*sizeof(float)));
    assert(!std::memcmp(one.data(), many.data(), one.size()*sizeof(float)));
    if (M >= 5 && M <= 8) {
        std::fill(many.begin(), many.end(), NAN);
        emu::launch((R+3)/4, 1, 1, 1024, [&] { vj_q4_hc_down_ahead8(k); });
        assert(!std::memcmp(old.data(), many.data(), old.size()*sizeof(float)));
    }
    if (M == 8) {
        std::fill(many.begin(), many.end(), NAN);
        emu::launch((R+3)/4, 1, 1, 1024, [&] { vj_q4_down_full8(k); });
        assert(!std::memcmp(one.data(), many.data(), many.size()*sizeof(float)));
    }
    std::printf("test_emu_mix_down_rows M=%u: BIT-EXACT PASS\n", M);
}

// Compare to a serial grouping, including bit 31, hot experts split
// across eight tasks and a full set of 256 distinct experts.
static void test_emu_plan_masks() {
    for (uint32_t m : {1u, 4u, 17u, 32u}) for (uint32_t stride : {0u, 1u, 8u, 53u}) {
        std::vector<uint32_t> ids(m*8);
        std::vector<std::vector<uint32_t>> picks(257);
        for (uint32_t i = 0; i < ids.size(); ++i) {
            ids[i] = ((i/8)*stride + i%8 + 253u) & 255u;
            picks[ids[i]].push_back(i);
        }
        for (uint32_t i = 0; i < m; ++i) picks[256].push_back(i);
        std::vector<MoeTask> tasks(264);
        uint32_t count = 0, expected = 0;
        for (const auto& list : picks) expected += (list.size()+3)/4;
        MoePlanKA a{addr(ids.data()), addr(tasks.data()), addr(&count), m, 256, 8, 0};
        emu::launch(1, 1, 1, 256, [&] { vj_q4_moe_plan(a); });
        assert(count == expected);
        std::vector<bool> seen(m*9);
        for (uint32_t i = 0; i < count; ++i) {
            const auto& t = tasks[i];
            const bool shared = t.expert_id == 0xffffu;
            assert(shared || t.expert_id < 256u);
            const auto& list = picks[shared ? 256u : t.expert_id];
            size_t start = 0;
            while (start < list.size() && list[start] != (shared ? t.m[0] : 8u*t.m[0]+t.slot[0])) start += 4;
            assert(start < list.size() && t.count == std::min<size_t>(4, list.size()-start));
            for (uint32_t j = 0; j < t.count; ++j) {
                const uint32_t p = list[start+j];
                assert(t.m[j] == (shared ? p : p/8) && t.slot[j] == (shared ? 8u : p%8));
                const uint32_t at = t.m[j]*9 + t.slot[j];
                assert(!seen[at]); seen[at] = true;
            }
        }
        assert(std::find(seen.begin(), seen.end(), false) == seen.end());
    }
    std::puts("test_emu_plan_masks: PASS");
}

static void test_draft_vocab() {
    assert(draft_vocab_limit(nullptr) == 98304 && draft_vocab_limit("248320") == kVocab);
    for (auto s : {"0", "", "-1", "12x", "248321", "4294967296"}) assert(!draft_vocab_limit(s));
    for (uint32_t ranks : {1u, 3u}) {
        std::vector<uint32_t> priority(kVocab);
        uint32_t pos = 0;
        for (uint32_t r = 0; r < ranks; ++r) {
            const auto s = make_shard(r, ranks);
            const uint32_t chunk = (s.voc + 63) / 64;
            for (uint32_t g = 0; g < 64; ++g)
                for (uint32_t w = 0; w < 4; ++w)
                    for (uint32_t i = g*chunk+w; i < std::min(s.voc, (g+1)*chunk); i += 4)
                        priority[s.voc0+i] = ++pos;
        }
        for (uint32_t n : {1u, 65536u, 98304u, 247968u, 248000u, kVocab}) {
            uint32_t last = 0, count = 0;
            for (uint32_t r = 0; r < ranks; ++r) {
                auto ids = draft_head_rows(r, ranks, n);
                assert(ids.empty() == (n >= 248000));
                visit_head_rows(ids.size(), [&](uint32_t j) {
                    const auto id = ids[j];
                    assert(id < ((n+31u)&~31u) || id >= 248000);
                    assert(priority.at(id) > last);
                    last = priority[id]; ++count;
                });
            }
            if (n < 248000) assert(count == ((n+31u)&~31u) + 320);
        }
    }
}

static void test_q6k_verify_head() {
    test_draft_vocab();
    // Odd chunk length, nonzero TP offset and ties across wave slices.
    constexpr uint32_t V = 64*33-11, M = 9;
    std::vector<uint8_t> lo(V*1024), hi(V*512);
    uint32_t seed = 9513;
    auto next = [&] { seed = seed*1664525u+1013904223u; return seed >> 24; };
    for (auto& v : lo) v = next();
    for (auto& v : hi) v = next();
    std::vector<uint16_t> scales(V*128);
    for (auto& v : scales) v = f32_to_f16_bits((int(next())-128)*.0001f);
    auto x = synth_f32(M*kD, 9514, -1.f, 1.f);
    std::fill_n(x.begin(), kD, 0.f);
    std::vector<int8_t> q(M*kD);
    std::vector<float> d(M*64);
    std::vector<int32_t> sums(M*64);
    quantize_act(x.data(), M*kD, q.data(), d.data(), sums.data());
    std::vector<float> scores(M*V, 123.f), ref(M*V, -123.f), best(M*64), second(best), rb(best), rs(best);
    std::vector<uint32_t> idx(M*64), ri(idx);
    LmHeadQ6KKA a{addr(lo.data()), addr(hi.data()), addr(scales.data()), addr(q.data()), addr(d.data()), addr(sums.data()),
                  addr(best.data()), addr(idx.data()), addr(second.data()), addr(scores.data()), M, V, 82784, 0};
    for (uint32_t t = 0; t < M; ++t) {
        auto one = a;
        one.M = 1; one.xq = addr(q.data()+t*kD); one.xd = addr(d.data()+t*64); one.xs = addr(sums.data()+t*64);
        one.part_val1 = addr(rb.data()+t*64); one.part_idx1 = addr(ri.data()+t*64);
        one.part_val2 = addr(rs.data()+t*64); one.out_logits = addr(ref.data()+t*V);
        emu::launch(64, 1, 1, 1024, [&] { vj_q4_lm_head_q6k(one); });
        one.part_val1 = addr(best.data()+t*64); one.part_idx1 = addr(idx.data()+t*64);
        one.part_val2 = addr(second.data()+t*64); one.out_logits = addr(scores.data()+t*V);
        emu::launch(64, 1, 1, 1024, [&] { vj_q4_head_retain(one); });
        assert(!std::memcmp(scores.data()+t*V, ref.data()+t*V, V*sizeof(float)));
        assert(!std::memcmp(best.data()+t*64, rb.data()+t*64, 64*sizeof(float)));
        assert(!std::memcmp(second.data()+t*64, rs.data()+t*64, 64*sizeof(float)));
        assert(!std::memcmp(idx.data()+t*64, ri.data()+t*64, 64*sizeof(uint32_t)));
        // Independent scan in the original four-wave tie order.
        for (uint32_t group = 0; group < 64; ++group) {
            constexpr uint32_t chunk = (V + 63u) / 64u;
            const uint32_t beg = group * chunk, end = std::min(beg + chunk, V);
            float b1 = -3.40282347e+38f, b2 = b1;
            uint32_t id = 0;
            for (uint32_t w = 0; w < 4; ++w)
                for (uint32_t r = beg + w; r < end; r += 4) {
                    const float v = ref[t * V + r];
                    if (v > b1) { b2 = b1; b1 = v; id = r + one.voc_offset; }
                    else if (v > b2) b2 = v;
                }
            const uint32_t j = t * 64 + group;
            assert(b1 == rb[j] && b2 == rs[j] && id == ri[j]);
        }
    }
    // Tiny compact draft: map tail ids to the last 320 synthetic rows.
    for (uint32_t t : {0u, 1u}) {
        float first = -1e30f, next_score = first, got = first, runner = first;
        uint32_t winner = 0, got_id = 0;
        auto source = [](uint32_t id) { return id < 32 ? id : V-(kVocab-id); };
        for (uint32_t rank = 0; rank < 3; ++rank) {
            auto ids = draft_head_rows(rank, 3, 32);
            auto l = lo, h = hi; auto d2 = scales;
            for (size_t j = 0; j < ids.size(); ++j) {
                const auto i = source(ids[j]);
                std::copy_n(lo.data()+1024*i, 1024, l.data()+1024*j);
                std::copy_n(hi.data()+512*i, 512, h.data()+512*j);
                std::copy_n(scales.data()+128*i, 128, d2.data()+128*j);
            }
            visit_head_rows(ids.size(), [&](uint32_t j) {
                float v = ref[t*V+source(ids[j])];
                if (v > first) { next_score = first; first = v; winner = ids[j]; }
                else next_score = std::max(next_score, v);
            });
            auto b = a;
            b.wq = addr(l.data()); b.wh = addr(h.data()); b.wd = addr(d2.data());
            b.M = 1; b.voc_local = ids.size(); b.voc_offset = 0; b.out_logits = 0;
            b.xq = addr(q.data()+t*kD); b.xd = addr(d.data()+t*64); b.xs = addr(sums.data()+t*64);
            std::fill_n(best.begin(), 64, 1e30f);
            emu::launch(64, 1, 1, 1024, [&] { vj_q4_head_retain(b); });
            uint32_t id; float v1, v2;
            ArgmaxFinalKA f{b.part_val1,b.part_idx1,b.part_val2,addr(&id),addr(&v1),addr(&v2),1,64,1};
            emu::launch(1,1,1,64,[&] { vj_q4_argmax_final(f); });
            if (v1 > got) { runner = std::max(got,v2); got = v1; got_id = ids.at(id); }
            else runner = std::max(runner,v1);
        }
        assert(winner == got_id && !memcmp(&first,&got,4) && !memcmp(&next_score,&runner,4));
    }
    for (uint32_t m : {2u, 3u, 5u, 6u}) {
        a.M = m;
        // Sample both the first slice (ties) and the short final slice.
        for (int group : {0, 63}) {
            emu::g_only = group;
            std::fill(scores.begin(), scores.end(), NAN);
            std::fill(best.begin(), best.end(), NAN);
            std::fill(second.begin(), second.end(), NAN);
            std::fill(idx.begin(), idx.end(), ~0u);
            emu::launch(64,1,1,1024,[&] {
                if (m == 2) vj_q4_head_two(a);
                else if (m == 3) vj_q4_head_three(a);
                else if (m == 5) vj_q4_head_five(a);
                else vj_q4_head_six(a);
            });
            emu::g_only = -1;
            const unsigned chunk = (V+63)/64, first = group*chunk;
            for (unsigned i = 0; i < m; ++i) {
                const unsigned k = i*64+group;
                assert(!memcmp(&scores[i*V+first],&ref[i*V+first],std::min(chunk,V-first)*sizeof(float)));
                assert(!memcmp(&best[k],&rb[k],4) && !memcmp(&second[k],&rs[k],4) && idx[k] == ri[k]);
            }
        }
    }
    for (uint32_t m : {2u, 3u, 4u, 5u, 8u, 9u}) {
        std::fill(scores.begin(), scores.end(), NAN);
        std::fill(best.begin(), best.end(), NAN);
        std::fill(second.begin(), second.end(), NAN);
        std::fill(idx.begin(), idx.end(), ~0u);
        a.M = m;
        if (m <= 4u) emu::launch(64, 1, 1, 1024, [&] { vj_q4_lm_head_m4_q6k(a); });
        else emu::launch(64, (m + 7u) / 8u, 1, 1024, [&] { vj_q4_lm_head_m8_q6k(a); });
        assert(!std::memcmp(scores.data(), ref.data(), m*V*sizeof(float)));
        assert(!std::memcmp(best.data(), rb.data(), m*64*sizeof(float)));
        assert(!std::memcmp(second.data(), rs.data(), m*64*sizeof(float)));
        assert(!std::memcmp(idx.data(), ri.data(), m*64*sizeof(uint32_t)));
        if (m >= 5) {
            std::fill(scores.begin(), scores.end(), NAN);
            std::fill(best.begin(), best.end(), NAN);
            std::fill(second.begin(), second.end(), NAN);
            std::fill(idx.begin(), idx.end(), ~0u);
            emu::launch(64, (m+7u)/8u, 1, 1024, [&] { vj_q4_head_signed8(a); });
            assert(!std::memcmp(scores.data(), ref.data(), m*V*sizeof(float)));
            assert(!std::memcmp(best.data(), rb.data(), m*64*sizeof(float)));
            assert(!std::memcmp(second.data(), rs.data(), m*64*sizeof(float)));
            assert(!std::memcmp(idx.data(), ri.data(), m*64*sizeof(uint32_t)));
        }
        std::printf("test_q6k_verify_head M=%u: BIT-EXACT PASS\n", m);
    }
}

static void test_emu_moe_up_grp_f32_exact() {
    // Compare moe_up_grp_f32_{q4k_q8,q5k_q8,q5k_q5k} bit-for-bit against row-by-row moe_up_hiocc_*
    // across sliding top-8 sets (tasks of count 1, 2, 3, and 4) for both TP3 ff=160 and ff=192!
    for (uint32_t ff : {160u, 192u}) {
        constexpr uint32_t M = 5u, ne = 12u;
        const uint32_t n_out = 9u * M * ff;
        // Use the device half-wave quantizer, not the host division variant.
        const uint32_t size = 9u*ff;
        std::vector<int8_t> pq(size), rq(size);
        std::vector<float> pd(size/32), rd(size/32);
        std::vector<int32_t> ps(size/32), rs(size/32);
        auto pack_ref = [&](const float* h) {
            emu::launch((size+63)/64, 1, 1, 64, [&] {
                const uint32_t i = blockIdx.x*64 + threadIdx.x;
                const bool valid = i < size, leader = valid && !(i&31);
                quant32_halfwave(valid ? h[i] : 0.f, valid ? &rq[i] : nullptr,
                                 leader ? &rd[i/32] : nullptr, leader ? &rs[i/32] : nullptr);
            });
        };
        std::vector<uint32_t> top_idx(M * 8u);
        for (uint32_t i = 0; i < M * 8u; ++i) top_idx[i] = i / 8u + i % 8u; // counts 1, 2, 3, 4!
        std::vector<MoeTask> tasks(40);
        uint32_t n_tasks = 0;
        MoePlanKA pka{addr(top_idx.data()), addr(tasks.data()), addr(&n_tasks), M, ne, 8u, 0};
        emu::launch(1, 1, 1, 256, [&] { vj_q4_moe_plan(pka); });
        // Experts 4..7 and the shared expert each need a second task.
        assert(n_tasks == ne + 4u + 2u);

        auto x = synth_f32(M * kD, 9101 + ff, -0.5f, 0.5f);
        std::vector<int8_t> xq(M * kD);
        std::vector<float> xd(M * 64u);
        std::vector<int32_t> xs(M * 64u);
        for (uint32_t m = 0; m < M; ++m)
            quantize_act(x.data() + m * kD, kD, xq.data() + m * kD, xd.data() + m * 64u, xs.data() + m * 64u);

        const size_t q_exp = size_t(ne) * 2u * ff * 1024u;
        const size_t h_exp = size_t(ne) * 2u * ff * 256u;
        const size_t d_exp = size_t(ne) * 2u * ff * 64u;
        std::vector<uint8_t> ewq(q_exp), ewh(h_exp), swq5(2u * ff * 1024u), swh5(2u * ff * 256u);
        std::vector<uint32_t> ewd(d_exp), swd5(2u * ff * 64u);
        std::vector<int8_t> swq8(2u * ff * kD);
        std::vector<uint16_t> swd8(2u * ff * 64u);
        auto rfill = [](auto& v, uint32_t seed) {
            uint32_t s = seed;
            for (auto& e : v) { s = s * 1664525u + 1013904223u; e = static_cast<typename std::decay_t<decltype(v)>::value_type>(s >> 16); }
        };
        rfill(ewq, 9201 + ff); rfill(ewh, 9202 + ff); rfill(swq5, 9203 + ff); rfill(swh5, 9204 + ff); rfill(swq8, 9205 + ff);
        auto dfill = [](std::vector<uint32_t>& v, uint32_t seed) {
            auto f = synth_f32(v.size() * 2u, seed, -0.02f, 0.02f);
            for (size_t i = 0; i < v.size(); ++i)
                v[i] = uint32_t(f32_to_f16_bits(f[2 * i])) | (uint32_t(f32_to_f16_bits(f[2 * i + 1])) << 16);
        };
        dfill(ewd, 9206 + ff); dfill(swd5, 9207 + ff);
        // Reuse the random Q5K planes for both the injected site and final mixer.
        for (uint32_t stride : {256u, 260u}) {
            assert(ewq.size() >= kHcDim*128 && ewh.size() >= kHcDim*32 && ewd.size() >= kHcDim*8);
            auto raw = synth_f32(2*stride, 7370, -4.f, 4.f);
            auto xn = synth_f32(2*kHcDim, 7371, -2.f, 2.f);
            auto run = [&](bool parallel) {
                std::vector<uint32_t> result(2*kD + 2*kD/4 + 256 + 8);
                auto* q = result.data()+2*kD;
                auto* d = q+2*kD/4;
                HcUpMixKKA a{addr(ewq.data()),addr(ewh.data()),addr(ewd.data()),addr(raw.data()),
                    stride == 260 ? addr(d+256) : 0,addr(xn.data()),addr(result.data()),addr(q),addr(d),addr(d+128),2,stride};
                if (parallel) emu::launch(64,2,1,512,[&] { vj_q4_draft_mix(a); });
                else emu::launch(64,2,1,256,[&] { vj_q4_hc_up_mix_q5k(a); });
                return result;
            };
            assert(run(true) == run(false));
        }
        auto sf = synth_f32(swd8.size(), 9208 + ff, 0.001f, 0.02f);
        for (size_t i = 0; i < swd8.size(); ++i) swd8[i] = f32_to_f16_bits(sf[i]);

        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> ref_h(n_out, 0.0f), grp_h(n_out, 0.0f);
            const uint64_t sh_wq = mode == 2 ? addr(swq5.data()) : addr(swq8.data());
            const uint64_t sh_wh = mode == 2 ? addr(swh5.data()) : 0ull;
            const uint64_t sh_wd = mode == 2 ? addr(swd5.data()) : addr(swd8.data());
            const uint32_t ef = mode == 0 ? kWFmtQ4K : kWFmtQ5K;
            const uint32_t sf_t = mode == 2 ? kWFmtQ5K : kWFmtQ8;
            for (uint32_t m = 0; m < M; ++m) {
                MoeUpKKA one{addr(ewq.data()), mode == 0 ? 0ull : addr(ewh.data()), addr(ewd.data()),
                             sh_wq, sh_wh, sh_wd,
                             addr(xq.data() + m * kD), addr(xd.data() + m * 64u), addr(xs.data() + m * 64u),
                             addr(top_idx.data() + m * 8u), addr(ref_h.data() + m * 9u * ff), 0, 0,
                             1u, ff, ef, sf_t};
                emu::launch(ff / 8u, 9u, 1, 256, [&] {
                    if (mode == 0) vj_q4_moe_up_hiocc_q4k_q8(one);
                    else if (mode == 1) vj_q4_moe_up_hiocc_q5k_q8(one);
                    else vj_q4_moe_up_hiocc_q5k_q5k(one);
                });
                if (mode < 2 && !m) {
                    std::vector<float> wide(9u*ff, NAN);
                    one.h_xq = addr(wide.data());
                    emu::launch(ff/8u, 9u, 1, 512, [&] {
                        if (!mode) vj_q4_up_wide_q4k(one);
                        else vj_q4_up_wide_q5k(one);
                    });
                    assert(!std::memcmp(ref_h.data(), wide.data(), wide.size()*sizeof(float)));
                    std::fill(wide.begin(), wide.end(), NAN);
                    emu::launch(ff/8u, 9u, 1, 512, [&] {
                        if (!mode) vj_q4_up_first_q4k(one);
                        else vj_q4_up_first_q5k(one);
                    });
                    assert(!std::memcmp(ref_h.data(), wide.data(), wide.size()*sizeof(float)));
                    pack_ref(wide.data());
                    one.h_xq = addr(pq.data()); one.h_xd = addr(pd.data()); one.h_xs = addr(ps.data());
                    emu::launch(ff/32, 9, 1, 1024, [&] {
                        if (!mode) vj_q4_pack_up_q4k(one);
                        else vj_q4_pack_up_q5k(one);
                    });
                    assert(pq == rq && ps == rs && !memcmp(pd.data(),rd.data(),rd.size()*4));
                    std::fill(pq.begin(),pq.end(),-128);
                    std::fill(pd.begin(),pd.end(),NAN);
                    std::fill(ps.begin(),ps.end(),-1);
                    emu::launch(ff/32, 9, 1, 1024, [&] {
                        if (!mode) vj_q4_pack_ahead_q4k(one);
                        else vj_q4_pack_ahead_q5k(one);
                    });
                    assert(pq == rq && ps == rs && !memcmp(pd.data(),rd.data(),rd.size()*4));
                }
            }
            MoeGrpUpKA gka{addr(ewq.data()), mode == 0 ? 0ull : addr(ewh.data()), addr(ewd.data()),
                           sh_wq, sh_wh, sh_wd,
                           addr(xq.data()), addr(xd.data()), addr(xs.data()),
                           addr(tasks.data()), addr(&n_tasks), addr(grp_h.data()), 0, 0, ff, 0};
            for (uint32_t single : {0u, 1u, 2u, 3u, 4u}) {
                if (single >= 2 && mode == 2) continue;
                gka.single_pass = single == 1 || single == 2;
                std::fill(grp_h.begin(), grp_h.end(), NAN);
                const uint32_t pairs = single == 4 ? 16u : gka.single_pass ? 4u : 8u;
                emu::launch(ff / pairs, n_tasks + 4u, 1, single == 4 ? 1024 : single == 3 ? 512 : 256, [&] {
                    if (single == 4 && mode == 0) vj_q4_up16_q4k(gka);
                    else if (single == 4) vj_q4_up16_q5k(gka);
                    else if (single == 3 && mode == 0) vj_q4_prefill_up_q4k(gka);
                    else if (single == 3) vj_q4_prefill_up_q5k(gka);
                    else if (single == 2 && mode == 0) vj_q4_check_up_q4k(gka);
                    else if (single == 2) vj_q4_check_up_q5k(gka);
                    else if (mode == 0) vj_q4_moe_up_grp_f32_q4k_q8(gka);
                    else if (mode == 1) vj_q4_moe_up_grp_f32_q5k_q8(gka);
                    else vj_q4_moe_up_grp_f32_q5k_q5k(gka);
                });
                assert(!std::memcmp(ref_h.data(), grp_h.data(), ref_h.size() * sizeof(float)));
            }
        }

        // Also compare moe_dn_grp_f32_{q5k_q8,q6k_q8,q5k_q5k} + moe_reduce BIT-FOR-BIT against row-by-row moe_down_f32_* (and slots_*)!
        auto h_f32 = synth_f32(n_out, 9301 + ff, -1.0f, 1.0f);
        auto top_w = synth_f32(M * 8u, 9302 + ff, 0.05f, 0.25f);
        auto sh_g = synth_f32(M, 9303 + ff, 0.1f, 0.9f);
        const uint32_t nb = ff / 32u;
        std::vector<uint8_t> d_ewq(size_t(ne) * kD * (ff / 2u)), d_ewh5(size_t(ne) * kD * (ff / 8u)), d_ewh6(size_t(ne) * kD * (ff / 4u));
        std::vector<uint32_t> d_ewd(size_t(ne) * kD * nb), d_swd5(size_t(kD) * nb);
        std::vector<uint8_t> d_swq5(size_t(kD) * (ff / 2u)), d_swh5(size_t(kD) * (ff / 8u));
        std::vector<int8_t> d_swq8(size_t(kD) * ff);
        std::vector<uint16_t> d_swd8(size_t(kD) * nb);
        rfill(d_ewq, 9311 + ff); rfill(d_ewh5, 9312 + ff); rfill(d_ewh6, 9313 + ff);
        rfill(d_swq5, 9314 + ff); rfill(d_swh5, 9315 + ff); rfill(d_swq8, 9316 + ff);
        dfill(d_ewd, 9317 + ff); dfill(d_swd5, 9318 + ff);
        auto dsf = synth_f32(d_swd8.size(), 9319 + ff, 0.001f, 0.02f);
        for (size_t i = 0; i < d_swd8.size(); ++i) d_swd8[i] = f32_to_f16_bits(dsf[i]);

        for (int mode = 0; mode < 3; ++mode) {
            // mode 0: Q5K/Q8, mode 1: Q6K/Q8, mode 2: Q5K/Q5K
            const uint64_t ewh_p = (mode == 1) ? addr(d_ewh6.data()) : addr(d_ewh5.data());
            const uint64_t sh_wq = (mode == 2) ? addr(d_swq5.data()) : addr(d_swq8.data());
            const uint64_t sh_wh = (mode == 2) ? addr(d_swh5.data()) : 0ull;
            const uint64_t sh_wd = (mode == 2) ? addr(d_swd5.data()) : addr(d_swd8.data());
            const uint32_t ef = (mode == 1) ? kWFmtQ6K : kWFmtQ5K;
            const uint32_t sf_t = (mode == 2) ? kWFmtQ5K : kWFmtQ8;
            std::vector<float> ref_out(M * kD, 0.0f), slot_out(M * 9u * kD, 0.0f), grp_out(M * kD, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                MoeDownKKA one{addr(d_ewq.data()), ewh_p, addr(d_ewd.data()), sh_wq, sh_wh, sh_wd,
                               addr(h_f32.data() + m * 9u * ff), 0, 0,
                               addr(top_idx.data() + m * 8u), addr(top_w.data() + m * 8u), addr(sh_g.data() + m),
                               addr(ref_out.data() + m * kD), 1u, ff, ef, sf_t};
                if (mode < 2 && ff <= 256u && m == 0u) {
                    emu::launch(kD / 8u, 1u, 1, 576, [&] {
                        if (mode == 0) vj_q4_slots_q5k_q8(one);
                        else vj_q4_slots_q6k_q8(one);
                    });
                    std::vector<float> wide(kD, NAN);
                    one.out = addr(wide.data());
                    emu::launch(kD / 16u, 1u, 1, 576, [&] {
                        if (!mode) vj_q4_slots16_q5k(one);
                        else vj_q4_slots16_q6k(one);
                    });
                    assert(!std::memcmp(ref_out.data(), wide.data(), kD*sizeof(float)));
                    std::fill(wide.begin(), wide.end(), NAN);
                    emu::launch(kD / 16u, 1u, 1, 576, [&] {
                        if (!mode) vj_q4_slots_full_q5k(one);
                        else vj_q4_slots_full_q6k(one);
                    });
                    assert(!std::memcmp(ref_out.data(), wide.data(), kD*sizeof(float)));
                    auto check_send = [&](bool packed) {
                        SendTest cells;
                        SendDownKA ka{one,cells.dst};
                        std::fill(wide.begin(),wide.end(),NAN);
                        emu::launch(kD/16,1,1,576,[&] {
                            if (packed) {
                                if (!mode) vj_q4_send_pack_q5k(ka);
                                else vj_q4_send_pack_q6k(ka);
                            } else {
                                if (!mode) vj_q4_send_down_q5k(ka);
                                else vj_q4_send_down_q6k(ka);
                            }
                        });
                        assert(!std::memcmp(ref_out.data(),wide.data(),kD*sizeof(float)));
                        cells.check(ref_out.data());
                    };
                    check_send(false);
                    pack_ref(h_f32.data());
                    one.h_xq = addr(rq.data()); one.h_xd = addr(rd.data()); one.h_xs = addr(rs.data());
                    std::fill(wide.begin(), wide.end(), NAN);
                    emu::launch(kD/16, 1, 1, 576, [&] {
                        if (!mode) vj_q4_pack_down_q5k(one);
                        else vj_q4_pack_down_q6k(one);
                    });
                    assert(!std::memcmp(ref_out.data(), wide.data(), kD*sizeof(float)));
                    check_send(true);
                } else {
                    emu::launch(kD / 16u, 1u, 1, 256, [&] {
                        if (mode == 0) vj_q4_moe_down_f32_q5k_q8(one);
                        else if (mode == 1) vj_q4_moe_down_f32_q6k_q8(one);
                        else vj_q4_moe_down_f32_q5k_q5k(one);
                    });
                    if (mode == 2 && m == 0 && (ff == 160 || ff == 192)) {
                        std::vector<float> draft(kD, NAN);
                        one.out = addr(draft.data());
                        emu::launch(kD / 16u, 1, 1, 576, [&] { vj_q4_draft_slots(one); });
                        assert(!std::memcmp(ref_out.data(), draft.data(), kD*sizeof(float)));
                    }
                }
            }
            MoeGrpDownKA gdka{addr(d_ewq.data()), ewh_p, addr(d_ewd.data()), sh_wq, sh_wh, sh_wd,
                              addr(h_f32.data()), 0, 0, addr(top_w.data()), addr(sh_g.data()),
                              addr(tasks.data()), addr(&n_tasks), addr(slot_out.data()), ff, 0};
            emu::launch(kD / (ff <= 256u ? 128u : 64u), n_tasks + 4u, 1, 256, [&] {
                if (mode == 0) vj_q4_moe_dn_grp_f32_q5k_q8(gdka);
                else if (mode == 1) vj_q4_moe_dn_grp_f32_q6k_q8(gdka);
                else vj_q4_moe_dn_grp_f32_q5k_q5k(gdka);
            });
            if (mode < 2 && ff <= 256u) {
                const auto baseline = slot_out;
                std::fill(slot_out.begin(), slot_out.end(), NAN);
                emu::launch(kD / 128u, n_tasks + 4u, 1, 1024, [&] {
                    if (!mode) vj_q4_check_dn_q5k(gdka);
                    else vj_q4_check_dn_q6k(gdka);
                });
                assert(!std::memcmp(baseline.data(), slot_out.data(), slot_out.size()*sizeof(float)));
                // The prefetched descriptors past n_tasks can be stale and
                // nonzero. They must never be used to address a weight.
                assert(n_tasks + 4 <= tasks.size());
                std::memset(tasks.data()+n_tasks, 0xee, 4*sizeof(MoeTask));
                std::fill(slot_out.begin(), slot_out.end(), NAN);
                emu::launch(kD / 128u, n_tasks + 4u, 1, 1024, [&] {
                    if (!mode) vj_q4_dn_plan_q5k(gdka);
                    else vj_q4_dn_plan_q6k(gdka);
                });
                assert(!std::memcmp(baseline.data(), slot_out.data(), slot_out.size()*sizeof(float)));
            }
            MoeReduceKA rka{addr(slot_out.data()), addr(grp_out.data()), addr(top_w.data()), addr(sh_g.data()), M, 0};
            emu::launch(kD / 64u, M, 1, 64, [&] { vj_q4_moe_reduce(rka); });
            assert(!std::memcmp(ref_out.data(), grp_out.data(), ref_out.size() * sizeof(float)));
        }
    }
    std::printf("test_emu_moe_up_dn_grp_f32_exact (ff=160,192 Q4K/Q5K/Q6K/Q8): BIT-EXACT PASS\n");
}

static void test_draft_inputs() {
    struct Host {
        void lookup_tok_embd(int32_t id, float* dst) const {
            for (uint32_t i=0; i<kD; ++i) dst[i] = float(id*13 + i);
        }
        void read_ple(const DraftInputs::Rows& key, float* dst) const {
            for (uint32_t i=0; i<kD; ++i) dst[i] = float(key[i/128]*17 + i);
        }
    } host;
    DraftInputs in;
    std::vector<float> tok, ple;
    for (unsigned n : {4u, kQ4MaxCheck, 2u, 3u, 1u}) {
        std::vector<int32_t> ids(n, 7);
        std::vector<DraftInputs::Rows> keys(n);
        std::vector<float> ref(n*kD), ref_ple(n*kD);
        for (unsigned i=0; i<n; ++i) {
            keys[i].fill(i+n);
            host.lookup_tok_embd(ids[i], ref.data()+i*kD);
            host.read_ple(keys[i], ref_ple.data()+i*kD);
            in.requested(ids[i], keys[i]);
            if (i+1<n) in.stage(host, ids[i], ref.data()+i*kD);
        }
        keys[0][15]++;
        assert(!in.reuse(host, ids, keys, tok, ple));
        keys[0][15]--;
        assert(in.reuse(host, ids, keys, tok, ple));
        assert(!std::memcmp(tok.data(), ref.data(), ref.size()*sizeof(float)));
        assert(!std::memcmp(ple.data(), ref_ple.data(), ref_ple.size()*sizeof(float)));
    }
}

static void test_ar_row(bool compact = false, uint32_t M = 4) {
    const uint32_t tag = 0xb371, cells = M*1024;
    std::vector<uint64_t> rx[3], tx[3];
    std::vector<float> block[3], combined(M*kD);
    for (unsigned r = 0; r < 3; ++r) {
        block[r] = synth_f32(M*kD, 8671+r, -2.f, 2.f);
        rx[r].resize(cells);
        for (unsigned m = 0; m < M; ++m) {
            for (unsigned j = 0; j < 704; ++j) rx[r][m*1024+j] = uint64_t(tag)<<48;
            for (unsigned k = 0; k < kD; ++k) {
                const unsigned i = m*kD+k;
                const auto bits = f32_to_f16_bits(block[r][i]);
                // Compact sends 32 Wave64 stripes in 11 tagged triples:
                // [0,4,8] ... [15,19,23], [24,28,27], [25,29,31], [26,30,_].
                unsigned cell = k%704, slot = k/704;
                if (compact) {
                    const unsigned stripe = k/256, t = k%256;
                    cell = (stripe/3)*256+t;
                    slot = stripe%3;
                    if (stripe >= 6 && t >= 192) {
                        cell = 512+(stripe-6)*64+(t-192);
                        slot = 2;
                    }
                }
                rx[r][m*1024+cell] |= uint64_t(bits)<<(16*slot);
                combined[i] += f16_bits_to_f32(bits);
            }
        }
    }
    auto inject = synth_f32(M*4, 8674, 0.f, 2.f), norm = synth_f32(kHcDim, 8675, .5f, 1.5f);
    for (unsigned me = 0; me < 3; ++me) for (bool next : {false,true}) {
        auto run = [&](bool reference) {
            auto res = synth_f32(M*kHcDim, 8676, -1.f, 1.f);
            std::vector<float> xn(res.size()), d(M*256);
            std::vector<int8_t> q(res.size());
            std::vector<int32_t> sums(d.size());
            ArHcCombineKA a{};
            a.hc = {addr(res.data()),addr(reference ? combined.data() : block[me].data()),addr(inject.data()),
                    next ? addr(norm.data()) : 0,addr(xn.data()),addr(q.data()),addr(d.data()),addr(sums.data()),M,1.e-6f};
            if (reference) emu::launch(4,M,1,256,[&]{vj_q4_hc_combine(a.hc);});
            else {
                a.ar.me = me; a.ar.tag = tag;
                for (unsigned r = 0; r < 3; ++r) {
                    tx[r].assign(cells,0);
                    a.ar.tx[r] = tx[r].data(); a.ar.rx[r] = rx[r].data();
                }
                if (compact) emu::launch(4,M,1,256,[&]{vj_q4_ar_compact(a);});
                else emu::launch(1,M,1,1024,[&]{vj_q4_ar_row(a);});
                for (unsigned r = 0; r < 3; ++r) if (me != r) assert(tx[r] == rx[me]);
            }
            std::vector<uint8_t> bytes;
            auto append = [&](const auto& v) {
                const auto* p = reinterpret_cast<const uint8_t*>(v.data());
                bytes.insert(bytes.end(),p,p+v.size()*sizeof(v[0]));
            };
            append(res); append(xn); append(q); append(d); append(sums);
            return bytes;
        };
        assert(run(false) == run(true));
    }
}

int main() {
    test_ar_row();
    for (unsigned m : {2,3,4,5,6}) test_ar_row(true, m);
    test_draft_inputs();
    test_q6k_verify_head();
    test_emu_plan_masks();
    test_emu_router_fused();
    test_emu_mix_down_rows(4u, 4096u);
    for (uint32_t m : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 17u, 32u}) test_emu_mix_down_rows(m);
    test_emu_gemv_q8_q4();
    test_emu_gemv_m4_exact();
    test_emu_bf16_exact();
    test_send_out();
    test_emu_tile16();
    test_emu_hc_streams();
    test_emu_hc_and_ple();
    test_emu_lin_attn();
    test_dense_split();
    test_emu_full_attn_dense_and_sparse();
    test_emu_qsa_order();
    test_sparse_quartets();
    test_qsa_prefill();
    test_emu_moe_and_lm_head();
    test_emu_moe_up_grp_f32_exact();
    test_draft_stages();
    test_emu_mtp_rollback();
    std::printf("ALL Q4 GPU KERNEL EMU TESTS PASSED!\n");
    return 0;
}
