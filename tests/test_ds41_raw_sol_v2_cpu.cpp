// SPDX-License-Identifier: AGPL-3.0-only
// CPU only: replay the lane schedules, not a second run of the reference.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/vm_ds41_dispatch.hpp"
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DS41_CSA_CPU_EMU 1
#define VJ_DS41_HC_PRE_V2_CPU_EMU 1
#include "ops/kernels/vj_ds41_raw_wob.hiph"
#include "ops/kernels/vj_ds41_sol_dot.hiph"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#include "ops/kernels/vj_ds41_csa.hip"
#include "ops/kernels/vj_ds41_rope_ring_device.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace {
using namespace vjds41trunk_b;
using namespace vegajet;
#define REQUIRE(x)                                                                                                     \
    do {                                                                                                               \
        if (!(x)) throw std::runtime_error(#x);                                                                        \
    } while (0)
std::mt19937 rng(44);
template <class T> uint64_t va(T& x) {
    return reinterpret_cast<uintptr_t>(x.data());
}
float sample() {
    return (int(rng() % 2048) - 1024) / 4096.f;
}
constexpr unsigned D = 5120;

void streams(unsigned cols, unsigned rows, unsigned fmt) {
    const unsigned nb = cols / 32;
    std::vector<uint4> w(rows * nb), lo(nb), hi(nb);
    std::vector<uint16_t> ws(rows * nb);
    std::vector<float> scale(nb), ref(rows), got(rows);
    std::vector<int> sum(nb);
    for (auto v : {&lo, &hi, &w})
        for (auto& b : *v)
            b = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
    for (auto& s : ws)
        s = 0x2000 + rng() % 2048;
    for (auto& s : scale)
        s = sample();
    for (auto& s : sum)
        s = int(rng() % 16384) - 8192;
    const auto sw = tb_make_srd(va(w)), ss = tb_make_srd(va(ws));
    const TrunkGemvBArgs p{va(w), va(ws), 0, 0, 0, rows, cols, fmt, 0, 0};
    std::vector<unsigned> order(rows / 16);
    for (unsigned i = 0; i < order.size(); ++i)
        order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (unsigned wg : order) {
        for (unsigned half = 0; half < 8; ++half) {
            const unsigned row = vjsol::chain_row(wg, half, 0);
            float a[2][32], b[2][32];
            for (unsigned j = 0; j < 32; ++j) {
                if (cols == 1280) {
                    float q[4];
                    sol_chain_quad(sw, ss, lo.data(), scale.data(), row & ~3u, j, q);
                    b[0][j] = q[row & 2];
                    b[1][j] = q[(row & 2) + 1];
                } else if (fmt == kW4A4)
                    vjraw::wob_pair(p, row, j, lo.data(), scale.data(), b[0][j], b[1][j]);
                for (unsigned i = 0; i < 2; ++i) {
                    const unsigned k = (row + i) * nb;
                    if (fmt == kW4A8) {
                        b[i][j] = sol_dual_lane(sw, ss, lo.data(), hi.data(), scale.data(), sum.data(), row + i, j);
                        a[i][j] = tb_row_lane<kW4A8>(sw, ss, lo.data(), hi.data(), scale.data(), sum.data(), 16 * k,
                                                     2 * k, j, nb);
                    } else
                        a[i][j] =
                            tb_row_lane<kW4A4>(sw, ss, lo.data(), nullptr, scale.data(), nullptr, 16 * k, 2 * k, j, nb);
                }
            }
            for (unsigned i = 0; i < 2; ++i) {
                ref[row + i] = vjhcv2::cpu::hc_dot_tree(a[i]);
                got[row + i] = vjhcv2::cpu::hc_dot_tree(b[i]);
            }
        }
    }
    if (fmt == kW4A8) {
        std::vector<unsigned> owners(rows);
        for (unsigned g = 0; g < vjsol::kDualGrid - vjsol::kMix; ++g)
            for (unsigned t = 0; t < vjsol::kDualThreads; t += 32)
                for (unsigned pass = 0; pass < 2; ++pass)
                    ++owners.at(vjsol::dual_row(g, t, pass));
        for (unsigned n : owners) REQUIRE(n == 1);
    }
    REQUIRE(!memcmp(ref.data(), got.data(), rows * 4));
    reinterpret_cast<unsigned char*>(got.data())[0] ^= 1;
    REQUIRE(memcmp(ref.data(), got.data(), rows * 4));
}

// The final 34 workers consume two 2560-float strips per router row.
// Compare the pre-Top6 logits with the unsplit ten-dot8 order.
void router(const std::vector<float>& y) {
    std::array<float, 136> ref{}, got{};
    std::vector<uint16_t> bf(136 * D);
    for (auto& u : bf)
        u = vjf::f2bf(sample());
    const auto score = [&](unsigned row, unsigned chunk) {
        float dot[64]{};
        for (unsigned j = 0; j < D; j += chunk * 512)
            for (unsigned lane = 0; lane < 64; ++lane)
                for (unsigned k = 0; k < chunk; ++k)
                    for (unsigned b = 0; b < 8; ++b) {
                        const unsigned c = j + lane * 8 + k * 512 + b;
                        dot[lane] = fmaf(vjf::as_f32(unsigned(bf[row * D + c]) << 16), y[c], dot[lane]);
                    }
        for (unsigned j = 0; j < 32; j++)
            dot[j] += dot[j + 32];
        return vjhcv2::cpu::hc_dot_tree(dot);
    };
    for (unsigned r = 0; r < 136; ++r)
        ref[r] = score(r, 1);
    for (unsigned wg = vjsol::kMegaMix; wg < vjsol::kMegaGrid; ++wg) {
        for (unsigned wave = 0; wave < 4; wave++) {
            const unsigned r = (wg - vjsol::kMegaMix) * 4 + wave;
            REQUIRE(r < 136);
            got[r] = score(r, 5);
        }
    }
    REQUIRE(!memcmp(ref.data(), got.data(), sizeof ref));
}

void hc(bool gamma, bool mega) {
    std::vector<float> x(4 * D), fn(24 * 4 * D), norm(D), base(24), sc(3), pin(4), ref(24), out(24), ys(160), y(D);
    for (auto a : {&x, &fn, &norm, &base, &sc, &pin})
        for (auto& v : *a)
            v = sample();
    std::vector<int8_t> q(D);
    vjhcv2::VjDs41HcPreV2Args a{};
    a.x = va(x);
    a.hc_fn = va(fn);
    a.hc_scale = va(sc);
    a.hc_base = va(base);
    a.pre_in = va(pin);
    a.pre = va(ref);
    a.post = a.pre + 16;
    a.comb = a.post + 16;
    a.norm_w = gamma ? va(norm) : 0;
    a.yq8 = va(q);
    a.yq8s = va(ys);
    a.y = va(y);
    a.flags = 5;
    a.dim = D;
    a.n = 1;
    a.iters = 20;
    a.hc_eps = 1e-6f;
    a.norm_eps = 1e-20f;
    vjhcv2::cpu::run(a);
    router(y);
    // Eight logical half-waves, one (mega) or two (dual) physical WGs
    // per mix. Reverse arrivals, including for the shared sum of squares.
    float dot[25], raw[D], parts[256];
    for (unsigned r = 0; r <= 24; ++r) {
        const unsigned row = r == 24 ? 0 : r, width = mega ? 256 : 128;
        for (int wg = 256 / width - 1; wg >= 0; --wg)
            for (unsigned i = 0; i < width; ++i) {
                REQUIRE(row * (256 / width) + wg < (mega ? vjsol::kMegaMix : vjsol::kMix));
                const unsigned j = wg * width + i;
                REQUIRE(j < 256);
                float acc[4]{};
                for (unsigned k = j * 4; k < 4 * D; k += 1024)
                    for (unsigned c = 0; c < 4; ++c)
                        acc[c] = fmaf(x[k + c], r == 24 ? x[k + c] : fn[4 * D * r + k + c], acc[c]);
                parts[j] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
        dot[r] = vjhcv2::cpu::block8_sum(parts);
    }
    const float inv = 1.f / sqrtf(dot[24] / (4 * D) + a.norm_eps);
    for (int i = 0; i < 24; i++)
        dot[i] *= inv;
    vj_ds41::hc_split_sinkhorn(dot, sc.data(), base.data(), out.data(), out.data() + 4, out.data() + 8, 20, a.hc_eps);
    REQUIRE(!memcmp(out.data(), ref.data(), 96));
    for (unsigned t = 0; t < 256; ++t) {
        float ss[4]{};
        for (unsigned j = t * 4; j < D; j += 1024)
            for (unsigned c = 0; c < 4; ++c) {
                const unsigned k = j + c;
                raw[k] = vjhcboundaryv3::collapse(pin[0], pin[1], pin[2], pin[3], x[k], x[D + k], x[2 * D + k],
                                                  x[3 * D + k]);
                ss[c] = fmaf(raw[k], raw[k], ss[c]);
            }
        parts[t] = (ss[0] + ss[1]) + (ss[2] + ss[3]);
    }
    const float rms = 1.f / sqrtf(vjhcv2::cpu::block8_sum(parts) / D + a.norm_eps);
    for (unsigned k = 0; k < D; k += 32) {
        float m = 0;
        for (unsigned i = k; i < k + 32; ++i) {
            if (gamma) raw[i] = (raw[i] * rms) * norm[i];
            const float f = gamma ? raw[i] : raw[i] * rms;
            REQUIRE(!memcmp(&f, &y[i], 4));
            m = fmaxf(m, fabsf(raw[i]));
        }
        const float s = gamma ? vjf::q8_scale(m) : vjf::q8_scale(m) * rms;
        REQUIRE(!memcmp(&s, &ys[k / 32], 4));
        for (unsigned i = k; i < k + 32; ++i)
            REQUIRE(q[i] == vjf::q8_code(raw[i], m));
    }
}

void ring_inputs() {
    // Reproduce the Card-0 bench's old shared-KV failure at slot zero.
    std::array<float, 512> kv{}, copy;
    std::array<float, 32> freq{};
    std::array<uint8_t, 128 * 528> ref{}, got{};
    for (auto& f : kv) f = sample();
    for (auto& f : freq) f = sample();
    copy = kv;
    vjds41spec::RopeRingFusedArgs r{};
    r.start_pos = 128;
    r.rope.n = 1;
    r.rope.table[0] = va(freq);
    r.rope.x[0] = va(kv);
    r.ring_dst = va(ref);
    vj_csa::attn_chain_rope_ring(r);
    r.ring_dst = va(got);
    vj_csa::attn_chain_rope_ring(r);
    REQUIRE(ref != got); // shared input rotated twice
    r.rope.x[0] = va(copy);
    vj_csa::attn_chain_rope_ring(r);
    REQUIRE(ref == got);
}

void attention(unsigned pos) {
    std::vector<uint8_t> win(128 * 528), cmp(129 * 288);
    for (unsigned i = 0; i < win.size(); ++i)
        win[i] = i % 528 < 512 ? rng() % 110 : 122 + rng() % 4;
    for (unsigned i = 0; i < cmp.size(); ++i)
        cmp[i] = i % 288 < 256 ? rng() : 12 + rng() % 6;
    std::vector<int> sel(129);
    for (int i = 0; i < 129; ++i)
        sel[i] = i % 7 ? i : -1;
    std::vector<float> q(512), rope(32), sink(1, -.5f);
    for (auto v : {&q, &rope})
        for (auto& f : *v)
            f = sample();
    std::vector<uint16_t> got(512), ref(512);
    unsigned status = 0;
    vjds41spec::MlaLatentArgs a{};
    a.win = va(win);
    a.cmp = va(cmp);
    a.sel = va(sel);
    a.qh = va(q);
    a.oq = va(ref);
    a.sink = va(sink);
    a.rope = va(rope);
    a.status = uintptr_t(&status);
    a.pos = pos;
    a.heads = 1;
    a.lat = 512;
    a.rope_dim = 64;
    a.win_slots = a.window = 128;
    a.n_sel = 129;
    a.win_stride = 528;
    a.cmp_stride = 288;
    a.flags = 1;
    a.pad = 4;
    a.softmax_scale = .044194174f;
    REQUIRE(!vj_ds41_cpu_csa_attn_split(a, 1, nullptr));
    const unsigned cv = (pos + 1) / 4, lo = pos < 127 ? 127 - pos : 0;
    float acc[4][512]{}, m[4], l[4]{}, al[4];
    auto ex = [](float x) { return x < -87 ? 0.f : expf(x); };
    for (unsigned p : {3u, 1u, 0u, 2u}) {
        m[p] = -1e30f;
        for (unsigned i = vjsol::plane_start(lo, p); i < 128 + cv; i += 16)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned t = i + j * 4;
                if (t >= 128 + cv || (t >= 128 && unsigned(sel[t - 128]) >= cv)) continue;
                float v[512], dot[64]{};
                for (unsigned k = 0; k < 512; ++k) {
                    v[k] = t < 128 ? vj_csa::decode_window_elem(win.data() + ((pos + 1 + t) & 127) * 528, k, 512)
                                   : vj_csa::decode_cmp_elem(cmp.data() + sel[t - 128] * 288, k, 512);
                    dot[k / 8] = fmaf(q[k], v[k], dot[k / 8]);
                }
                const float s = (vjhcv2::cpu::hc_dot_tree(dot) + vjhcv2::cpu::hc_dot_tree(dot + 32)) * a.softmax_scale;
                const bool higher = s > m[p];
                const float w = ex(higher ? m[p] - s : s - m[p]);
                l[p] = higher ? fmaf(l[p], w, 1.f) : l[p] + w;
                for (int k = 0; k < 512; k++)
                    acc[p][k] = higher ? fmaf(acc[p][k], w, v[k]) : fmaf(w, v[k], acc[p][k]);
                if (higher) m[p] = s;
            }
    }
    const float mx = *std::max_element(m, m + 4);
    float den = 0, o[512];
    for (unsigned p = 0; p < 4; ++p) {
        al[p] = ex(m[p] - mx);
        den = fmaf(l[p], al[p], den);
    }
    den += ex(sink[0] - mx);
    for (int k = 0; k < 512; k++)
        o[k] = vj_csa::bf16_round(
            (fmaf(acc[1][k], al[1], acc[0][k] * al[0]) + fmaf(acc[3][k], al[3], acc[2][k] * al[2])) / den);
    a.oq = va(got);
    csa_cpu_store_head(a, 0, rope.data(), o);
    REQUIRE(got == ref && !status);
}

void plan(const char* path) {
    setenv("VJ_DS41_FAST_PREFILL", "0", 1);
    setenv("VJ_DS41_DSPARK", "0", 1);
    setenv("VEGAJET_DS41_VERIFY", "0", 1);
    setenv("VJ_DS41_RAW_650GBS", "0", 1);
    setenv("VJ_DS41_RAW_MEGA_FUSE", "0", 1);
    unsetenv("VJ_DS41_RAW_SOL_V2");
    unsetenv("VJ_DS41_RAW_WOB_AR_OVERLAP");
    unsetenv("VJ_DS41_NO_DEFAULTS");
    REQUIRE(!vmplan::ds41_toggles_from_env().raw_sol_v2);
    apply_ds41_promoted_defaults();
    // SOL V2 + WO-B overlap are promoted; the fast-prefill metadata must NOT disable the scalar raw plan.
    const auto promoted = vmplan::ds41_toggles_from_env();
    REQUIRE(promoted.raw_sol_v2 && promoted.raw_wob_ar_overlap);
    setenv("VJ_DS41_RAW_SOL_V2", "0", 1);
    setenv("VJ_DS41_RAW_WOB_AR_OVERLAP", "0", 1);
    apply_ds41_promoted_defaults();
    REQUIRE(!vmplan::ds41_toggles_from_env().raw_sol_v2);
    setenv("VJ_DS41_RAW_SOL_V2", "1", 1);
    setenv("VJ_DS41_FAST_PREFILL", "1", 1);
    REQUIRE(vmplan::ds41_toggles_from_env().raw_sol_v2);
    for (const char* key : {"VJ_DS41_DSPARK", "VEGAJET_DS41_VERIFY"}) {
        setenv(key, "1", 1);
        REQUIRE(!vmplan::ds41_toggles_from_env().raw_sol_v2);
        setenv(key, "0", 1);
    }
    if (!path || !*path) return;
    // Plan lowering with FAST_PREFILL=1 must keep the scalar raw launch count/tag structure.
    setenv("VJ_DS41_FAST_PREFILL", "1", 1);
    bringup::Options bo;
    bo.tp = 3;
    bo.mtp = "none";
    bo.sizing_only = true;
    bo.probe_payload = false;
    bringup::Result r;
    std::string why;
    if (!bringup::open_and_plan(path, bo, &r, &why) || !r.ok()) throw std::runtime_error(why);
    unsigned dual = 0, pre = 0, mega = 0, down = 0, chain = 0;
    for (const auto& l : r.plan.launches) {
        dual += l.attrs.count("sol_dual");
        if (l.attrs.count("raw_mega")) {
            REQUIRE(l.attrs.count("sol_mega") && l.ops.front() == vm::ArTile);
            ++mega;
        }
        pre += l.tag == vmds41::kTagHcPreFused;
        chain += l.tag == vmds41::kTagAttnChain;
        if (l.tag == vmds41::kTagK7Down) {
            ++down;
            REQUIRE(!l.attrs.count("raw_650") && !l.attrs.count("k7_v2"));
        }
    }
    printf("SOL: %zu launches (target <280), dual=%u pre=%u mega=%u down=%u chain=%u\n", r.plan.launches.size(), dual,
           pre, mega, down, chain);
    REQUIRE(!r.report.bad_descriptors && !r.report.generic_fallbacks && r.plan.launches.size() == 383);
    REQUIRE(dual == 40 && !pre && mega == 40 && down == 40 && chain == 40);
}
} // namespace
int main(int argc, char** argv) try {
    streams(1280, 21 * 512, kW4A4);
    streams(5120, 1792, kW4A8);
    for (unsigned cols : {2048, 3072, 4096})
        streams(cols, D, kW4A4);
    for (bool mega : {false, true}) {
        hc(false, mega);
        hc(true, mega);
    }
    ring_inputs();
    for (unsigned p : {0, 1, 20, 127, 128, 255, 512})
        attention(p);
    plan(argc > 1 ? argv[1] : nullptr);
    puts("SOL V2 offline parity OK");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
