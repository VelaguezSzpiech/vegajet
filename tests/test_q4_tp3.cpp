#include <fcntl.h>
#include <sys/file.h>
// SPDX-License-Identifier: AGPL-3.0-only
// The merged launches of vj_q4_tp3_fused.hip against the separate kernels they replace, in the CPU emulator: 60 groups on each of three
// cards run as 180 processes that really wait for each other. Also: a card that never sends must be reported, not computed with.
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_gemv.hip"
#include "ops/kernels/q4/vj_q4_hc_ple.hip"
#include "ops/kernels/q4/vj_q4_kquant.hip"
#include "ops/kernels/q4/vj_q4_moe_grp.hip"
#include "ops/kernels/q4/vj_q4_tp3_fused.hip"

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace vegajet::q4;

static std::mt19937 g_rng(5);
template <class T> static T* shared(size_t n) {
    void* p = mmap(nullptr, n * sizeof(T) + 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); std::exit(1); }
    return static_cast<T*>(p);
}
static uint64_t addr(const void* p) { return reinterpret_cast<uint64_t>(p); }
static float* normal(size_t n, float s) { auto* p = shared<float>(n); std::normal_distribution<float> d(0, s); for (size_t i = 0; i < n; ++i) p[i] = d(g_rng); return p; }
static uint8_t* bytes(size_t n) { auto* p = shared<uint8_t>(n); for (size_t i = 0; i < n; ++i) p[i] = uint8_t(g_rng()); return p; }
static int8_t* codes(size_t n) { auto* p = shared<int8_t>(n); for (size_t i = 0; i < n; ++i) p[i] = int8_t(int(g_rng() % 255u) - 127); return p; }
static uint16_t* halves(size_t n, float s) { auto* p = shared<uint16_t>(n); std::normal_distribution<float> d(0, s); for (size_t i = 0; i < n; ++i) p[i] = f32_to_f16_bits(d(g_rng)); return p; }

struct Card {
    float *res, *res0, *blk, *inj, *xn, *xd, *lo;
    int8_t* xq;
    int32_t* xs;
    uint32_t *bar, *status;
    uint64_t* cells;
    SiteUpKA up{};
    OutArHcDownKA out{};
    MoeDnArHcDownKA moe{};
};

static double worst(const float* a, const float* b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) d += double(a[i] - b[i]) * double(a[i] - b[i]), s += double(b[i]) * double(b[i]);
    return std::sqrt(d / (s + 1e-30));
}

// Sliding top-8 sets give the planner tasks of every length 1..4.
static bool check_grouped(uint32_t ff) {
    constexpr uint32_t m = 4, ne = 11;
    const uint32_t n = 9u * m * ff, size = kD * ff;
    auto* ids = shared<uint32_t>(8 * m);
    for (uint32_t i = 0; i < 8 * m; ++i) ids[i] = i / 8 + i % 8;
    MoeTask tasks[36]{};
    uint32_t count = 0;
    MoePlanKA plan{addr(ids), addr(tasks), addr(&count), m, ne, 8, 0};
    emu::launch(1, 1, 1, 256, [&] { vj_q4_moe_plan(plan); });
    if (count != ne + 1) return false;
    MoeUpKKA up{addr(bytes(ne * size)), addr(bytes(ne * size / 4)), addr(halves(ne * size / 8, .001f)),
                addr(codes(2 * size)), 0, addr(halves(size / 16, .001f)),
                addr(codes(m * kD)), addr(normal(m * 64, .01f)), addr(bytes(m * 256)), addr(ids),
                addr(shared<int8_t>(n)), addr(shared<float>(n / 32)), addr(shared<int32_t>(n / 32)), m, ff, kWFmtQ5K, kWFmtQ8};
    emu::launch(ff / 32, 9 * m, 1, 256, [&] { vj_q4_moe_up_q5k_q8(up); });
    MoeGrpUpKA gu{up.exp_wq, up.exp_wh, up.exp_wd, up.sh_wq, up.sh_wh, up.sh_wd,
                  up.xq, up.xd, up.xs, addr(tasks), addr(&count), addr(shared<int8_t>(n)),
                  addr(shared<float>(n / 32)), addr(shared<int32_t>(n / 32)), ff, 0};
    emu::launch(ff / 32, count, 1, 256, [&] { vj_q4_moe_up_grp_q5k_q8(gu); });
    auto same = [](uint64_t a, uint64_t b, size_t len) { return !memcmp(reinterpret_cast<void*>(a), reinterpret_cast<void*>(b), len); };
    if (!same(up.h_xq, gu.h_xq, n) || !same(up.h_xd, gu.h_xd, n / 8) || !same(up.h_xs, gu.h_xs, n / 8)) return false;
    // Uneven weights: the final sum must round exactly like the kernel that does all nine slots itself.
    float weights[8 * m];
    for (uint32_t i = 0; i < 8 * m; ++i) weights[i] = .037f + .0113f * float(i * 7 % 13);
    auto *ref = shared<float>(m * kD), *out = shared<float>(m * kD);
    MoeDownKKA dn{addr(bytes(ne * size / 2)), addr(bytes(ne * size / 4)), addr(halves(ne * size / 16, .001f)),
                  addr(codes(size)), 0, addr(halves(size / 32, .001f)), up.h_xq, up.h_xd, up.h_xs,
                  addr(ids), addr(weights), addr(weights), addr(ref), m, ff, kWFmtQ6K, kWFmtQ8};
    emu::launch(kD / 16, m, 1, 256, [&] { vj_q4_moe_down_q6k_q8(dn); });
    MoeGrpDownKA gd{dn.exp_wq, dn.exp_wh, dn.exp_wd, dn.sh_wq, dn.sh_wh, dn.sh_wd,
                    gu.h_xq, gu.h_xd, gu.h_xs, dn.top_w, dn.sh_gate, addr(tasks), addr(&count),
                    addr(shared<float>(9 * m * kD)), ff, 0};
    emu::launch(kD / 32, count, 1, 256, [&] { vj_q4_moe_dn_grp_q6k_q8(gd); });
    MoeReduceKA reduce{gd.slot_out, addr(out), dn.top_w, dn.sh_gate, m, 0};
    emu::launch(kD / 64, m, 1, 64, [&] { vj_q4_moe_reduce(reduce); });
    return !memcmp(ref, out, m * kD * sizeof(float));
}

int main() {
    // Several hundred threads that wait for each other: one such test at a time on this machine.
    flock(open("/tmp/test_q4_tp3.lock", O_CREAT | O_RDWR, 0666), LOCK_EX);
    constexpr uint32_t kStride = 32u * 1024u;
    const uint32_t heads[3] = {12, 10, 10}, ffs[3] = {192, 160, 160};
    float *res0 = normal(kHcDim, 1), *inj = normal(4, .5f), *norm = normal(kHcDim, 1);
    // As in the engine every card holds the whole mix-down matrix.
    int8_t* dnq = codes(260u * kHcDim);
    uint16_t* dnd = halves(260u * 256u, .01f);
    auto* uq = codes(kHcDim * kHcLr);
    auto* ud = halves(kHcDim * 8u, .001f);
    int bad = 0;
    for (int kind = 0; kind < 3; ++kind)              // 0: attention product, 1: experts Q5_K, 2: experts Q6_K
    for (int cards : {1, 3}) for (uint32_t rows : {260u, 256u, 0u}) for (int lost = 0; lost < (cards == 3 && rows == 260u && kind == 0 ? 2 : 1); ++lost) {
        Card c[3];
        float *want_blk = shared<float>(kD), *part = shared<float>(kD);
        for (int r = 0; r < cards; ++r) {
            Card& x = c[r];
            x.res = shared<float>(kHcDim); memcpy(x.res, res0, kHcDim * 4u);
            x.blk = shared<float>(kD); x.xn = shared<float>(kHcDim); x.xd = shared<float>(256); x.lo = shared<float>(260);
            x.xq = shared<int8_t>(kHcDim); x.xs = shared<int32_t>(256); x.bar = shared<uint32_t>(16); x.status = shared<uint32_t>(16);
            x.cells = shared<uint64_t>(3u * kStride);
            x.inj = shared<float>(4); memcpy(x.inj, inj, 16);
            x.up = {addr(uq), addr(ud), addr(shared<float>(kD)), addr(shared<int8_t>(kD)), addr(shared<float>(64)), addr(shared<int32_t>(64))};
        }
        for (int r = 0; r < cards; ++r) {
            Card& x = c[r];
            vegajet::m5n::AllreduceKA ar{};
            ar.status = x.status; ar.me = uint32_t(r); ar.count = kD; ar.half = 1u; ar.tag = 7u;
            for (int p = 0; p < cards; ++p) ar.tx[p] = c[p].cells + size_t(r) * kStride, ar.rx[p] = x.cells + size_t(p) * kStride;
            const HcCombineKA hc{addr(x.res), addr(x.blk), addr(x.inj), addr(norm), addr(x.xn), addr(x.xq), addr(x.xd), addr(x.xs), 1u, 1e-6f};
            const uint32_t b60 = 0xFFFFFFC0u, b4 = 5u;  // the counter may wrap
            x.bar[0] = b60; x.bar[1] = b4;
            if (kind == 0) {
                const uint32_t K = cards == 1 ? 4096u : heads[r] * 128u;
                int8_t *wq = codes(size_t(kD) * K), *xq = codes(K);
                uint16_t* wd = halves(size_t(kD) * (K / 32u), .001f);
                float* xd = normal(K / 32u, .01f);
                x.out = {addr(wq), addr(wd), addr(xq), addr(xd), K, 0, ar, hc, addr(dnq), addr(dnd), addr(x.lo), rows, addr(x.bar), b60, b4, x.up};
                for (uint32_t i = 0; i < kD; ++i) {  // written out: the reference does not share code with either kernel
                    double s = 0;
                    for (uint32_t g = 0; g < K / 32u; ++g) {
                        int32_t t = 0;
                        for (uint32_t k = 0; k < 32u; ++k) t += int32_t(wq[size_t(i) * K + g * 32u + k]) * xq[g * 32u + k];
                        s += double(f16_bits_to_f32(wd[size_t(i) * (K / 32u) + g])) * xd[g] * t;
                    }
                    part[i] = float(s);
                }
            } else {
                const uint32_t ff = cards == 1 ? 512u : ffs[r], ne = 12u, hb = kind == 2 ? ff / 4u : ff / 8u;
                float *h = normal(9u * ff, 1), *w = normal(8, .3f), *g = normal(1, .5f);
                uint32_t* idx = shared<uint32_t>(8);
                for (uint32_t i = 0; i < 8u; ++i) idx[i] = (i * 5u + 1u) % ne;
                float* none = shared<float>(kD);
                MoeDownKKA k{addr(bytes(size_t(ne) * kD * ff / 2u)), addr(bytes(size_t(ne) * kD * hb)), addr(halves(size_t(ne) * kD * (ff / 16u), .001f)),
                             addr(codes(size_t(kD) * ff)), 0, addr(halves(size_t(kD) * (ff / 32u), .001f)), addr(h), 0, 0, addr(idx), addr(w), addr(g),
                             addr(none), 1u, ff, kind == 2 ? kWFmtQ6K : kWFmtQ5K, kWFmtQ8};
                x.moe = {k, ar, hc, addr(dnq), addr(dnd), addr(x.lo), rows, addr(x.bar), b60, b4, x.up};
                MoeDownKKA old = k;
                old.out = addr(part);
                emu::launch(kD / 16u, 1, 1, 256, [&] { if (kind == 2) vj_q4_moe_down_f32_q6k_q8(old); else vj_q4_moe_down_f32_q5k_q8(old); });
                if (cards == 3 && rows == 260 && r < 2) {
                    emu::launch(kD / 8u, 1, 1, 576, [&] { if (kind == 2) vj_q4_slots_q6k_q8(k); else vj_q4_slots_q5k_q8(k); });
                    if (memcmp(none, part, kD * sizeof(float))) {
                        fprintf(stderr, "slot parallel mismatch kind=%d ff=%u\n", kind, ff);
                        ++bad;
                    }
                }
            }
            for (uint32_t i = 0; i < kD; ++i) want_blk[i] += cards == 1 ? part[i] : f16_bits_to_f32(f32_to_f16_bits(part[i]));
        }
        std::vector<pid_t> pids;
        std::fflush(stdout);
        for (int r = 0; r < cards; ++r) for (uint32_t g = 0; g < 60u; ++g) {
            if (lost && r == 2 && g == 17u) continue;  // this group never runs
            const pid_t p = fork();
            if (p < 0) { perror("fork"); return 1; }
            if (p == 0) {
                emu::g_only = g;
                Card& x = c[r];
                auto go = [&](auto f) { emu::launch(60, 1, 1, 256, f); };
                if (kind == 0) { if (cards == 1) go([&] { out_ar_hc_down_impl<false>(&x.out); }); else go([&] { out_ar_hc_down_impl<true>(&x.out); }); }
                else if (kind == 1) { if (cards == 1) go([&] { moe_dn_ar_hc_down_impl<kWFmtQ5K, false>(&x.moe); }); else go([&] { moe_dn_ar_hc_down_impl<kWFmtQ5K, true>(&x.moe); }); }
                else { if (cards == 1) go([&] { moe_dn_ar_hc_down_impl<kWFmtQ6K, false>(&x.moe); }); else go([&] { moe_dn_ar_hc_down_impl<kWFmtQ6K, true>(&x.moe); }); }
                _exit(0);
            }
            pids.push_back(p);
        }
        for (pid_t p : pids) { int s; waitpid(p, &s, 0); if (!WIFEXITED(s) || WEXITSTATUS(s)) ++bad, std::printf("a group crashed\n"); }
        if (lost) {
            const bool told = c[0].status[0] && c[1].status[0] && c[2].status[0];
            std::printf("a group that never runs: %s\n", told ? "reported by all three cards" : "NOT REPORTED");
            bad += !told;
            continue;
        }
        // What the separate launches give: sum, residual, norm + codes, mix down.
        Card w;
        w.res = shared<float>(kHcDim); memcpy(w.res, res0, kHcDim * 4u);
        w.xn = shared<float>(kHcDim); w.xd = shared<float>(256); w.xq = shared<int8_t>(kHcDim); w.xs = shared<int32_t>(256); w.lo = shared<float>(260);
        HcCombineKA hc{addr(w.res), addr(want_blk), addr(inj), addr(norm), addr(w.xn), addr(w.xq), addr(w.xd), addr(w.xs), 1u, 1e-6f};
        emu::launch(kHc, 1, 1, 256, [&] { vj_q4_hc_combine(hc); });
        for (uint32_t i = 0; i < rows; ++i) {
            double s = 0;
            for (uint32_t g = 0; g < 256u; ++g) {
                int32_t t = 0;
                for (uint32_t k = 0; k < 32u; ++k) t += int32_t(dnq[i * kHcDim + g * 32u + k]) * w.xq[g * 32u + k];
                s += double(f16_bits_to_f32(dnd[i * 256u + g])) * w.xd[g] * t;
            }
            w.lo[i] = float(s);
        }
        for (int r = 0; r < cards; ++r) {
            const Card& x = c[r];
            uint32_t codes_off = 0;
            for (uint32_t i = 0; i < kHcDim; ++i) codes_off += x.xq[i] != w.xq[i];
            const double e = std::max({worst(x.blk, want_blk, kD), worst(x.res, w.res, kHcDim), worst(x.xn, w.xn, kHcDim), rows ? worst(x.lo, w.lo, rows) : 0.0});
            // Isolate the epilogue from upstream GEMV rounding; require bit parity including tiles 60..63.
            float mixed[kD]{}, scales[64]{}, inject[4];
            int8_t q[kD]{};
            int32_t sums[64]{};
            memcpy(inject, inj, sizeof inject);
            if (rows) {
                HcUpMixKA ref{addr(uq), addr(ud), addr(x.lo), rows == 260u ? addr(inject) : 0u, addr(x.xn),
                              addr(mixed), addr(q), addr(scales), addr(sums), 1u, rows, kWFmtQ8, 0};
                emu::launch(64, 1, 1, 256, [&] { vj_q4_hc_up_mix_q8(ref); });
                if (!kind && cards == 1) for (bool overlap : {false, true}) {
                    float y[kD]{}, yd[64]{}, yi[4]{};
                    int8_t yq[kD]{};
                    int32_t ys[64]{};
                    auto fast = ref;
                    fast.out_f32 = addr(y); fast.out_xq = addr(yq); fast.out_xd = addr(yd); fast.out_xs = addr(ys);
                    fast.inject = ref.inject ? addr(yi) : 0;
                    emu::launch(64, 1, 1, 1024, [&] {
                        if (overlap) vj_q4_hc_gate_first(fast);
                        else vj_q4_hc_raw_first(fast);
                    });
                    if (memcmp(mixed, y, sizeof y) || memcmp(q, yq, sizeof yq) || memcmp(scales, yd, sizeof yd) ||
                        memcmp(sums, ys, sizeof ys) || (ref.inject && memcmp(inject, yi, sizeof yi))) {
                        fprintf(stderr, "stream parallel mismatch rows=%u\n", rows);
                        ++bad;
                    }
                }
            }
            const bool up_ok = !memcmp(inject, x.inj, sizeof inject) && !memcmp(mixed, reinterpret_cast<void*>(x.up.mixed), sizeof mixed) &&
                               !memcmp(q, reinterpret_cast<void*>(x.up.xq), sizeof q) && !memcmp(scales, reinterpret_cast<void*>(x.up.xd), sizeof scales) &&
                               !memcmp(sums, reinterpret_cast<void*>(x.up.xs), sizeof sums);
            if (!up_ok) std::printf("mix-up mismatch on card %d\n", r);
            const uint32_t b60 = 0xFFFFFFC0u + (rows ? 180u : 60u);
            const bool ok = up_ok && e < 2e-4 && codes_off < 40u && !x.status[0] && x.bar[0] == b60 && x.bar[1] == 5u + (cards == 3 ? 4u : 0u) &&
                            !memcmp(x.res, c[0].res, kHcDim * 4u) && !memcmp(x.lo, c[0].lo, rows * 4u);
            bad += !ok;
            if (r == 0 || !ok) std::printf("%s, %d card(s), %3u rows of the next mix: card %d worst difference %.1e, %u codes differ by rounding%s\n",
                                           kind == 0 ? "attention product" : kind == 1 ? "experts Q5_K" : "experts Q6_K", cards, rows, r, e, codes_off, ok ? "" : "  FAIL");
        }
    }
    for (uint32_t ff : {160u, 192u}) if (!check_grouped(ff)) { std::printf("grouped mismatch ff=%u\n", ff); ++bad; }
    std::printf(bad ? "FAILED: %d\n" : "merged launches agree with the separate ones\n", bad);
    return bad ? 1 : 0;
}
