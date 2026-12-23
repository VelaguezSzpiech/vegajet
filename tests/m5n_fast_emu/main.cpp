// SPDX-License-Identifier: AGPL-3.0-only
// main LIBDIR M POS RANK: the launches of one block for M rows, once with the fast verify kernels and once row by row with
// the one-token kernels, arguments as vj_m5n_engine records them. "lanes": rows of several chats in one step. M = 0: the draft head against the full product.
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#define __device__
#include "core/m5n_model.hpp"
#include "ops/kernels/m5n/vj_m5n_draft_head_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"
namespace vm = vegajet::m5n;
namespace mk = ::m5n;
using vegajet::ops::GemvQ8FusedKA;
constexpr uint32_t D = 3072, NH = 8, kShare = 256;
std::mt19937 rng(11);
std::string dir, tag;
int fails = 0, cases = 0;
template <class T> using V = std::vector<T>;
float rf(float s) { return std::normal_distribution<float>(0, s)(rng); }
V<float> fv(size_t n, float s = 1) { V<float> v(n); for (auto& x : v) x = rf(s); return v; }
template <class T> uint64_t u(const T* p) { return reinterpret_cast<uint64_t>(p); }
struct Mat { V<int8_t> q; V<uint16_t> d; uint32_t rows, cols; };
Mat mat(uint32_t rows, uint32_t cols) {
    Mat m{V<int8_t>(size_t(rows) * cols), V<uint16_t>(size_t(rows) * cols / 32), rows, cols};
    for (auto& x : m.q) x = int8_t(rng());
    for (auto& x : m.d) { _Float16 h = _Float16(rf(0.0004f)); memcpy(&x, &h, 2); }
    return m;
}
template <class A> void run(const char* lib, const std::string& k, const A& a, uint32_t gx, uint32_t gy = 1, uint32_t block = 256) {
    void* so = dlopen((dir + "/" + lib + ".so").c_str(), RTLD_NOW | RTLD_LOCAL);
    auto f = so ? (void (*)(const void*, uint32_t, uint32_t, uint32_t))dlsym(so, ("run_" + k).c_str()) : nullptr;
    if (!f) { printf("%s\n", dlerror()); exit(2); }
    alignas(64) static uint8_t ka[4096];
    memcpy(ka, &a, sizeof a);
    f(ka, gx, gy, block);
}
void same(const char* what, const void* a, const void* b, size_t bytes) {
    ++cases;
    const auto *x = static_cast<const uint8_t*>(a), *y = static_cast<const uint8_t*>(b);
    size_t bad = 0;
    bool any = false;
    for (size_t i = 0; i < bytes; ++i) bad += x[i] != y[i], any |= x[i] != 0;
    if (bad || !any) ++fails, printf("FAIL %s %s: %zu of %zu bytes differ%s\n", tag.c_str(), what, bad, bytes, any ? "" : " (all zero)");
}
void finite(const char* what, const V<float>& v) {
    for (float x : v) if (!(fabsf(x) < 1e30f)) { ++fails, printf("FAIL %s %s: input not finite\n", tag.c_str(), what); return; }
}
struct Seg { const Mat* w; float* y; uint32_t stride; };
GemvQ8FusedKA part(const float* x, V<Seg> segs, uint32_t rg, uint32_t& wgs) {
    GemvQ8FusedKA a{};
    a.m = 1, a.rg = rg, a.scale = 1, a.x = u(x);
    wgs = 0;
    for (auto& s : segs) {
        const uint32_t i = a.nseg++, per = vegajet::ops::gemv_q8_fused_rows_per_group(s.w->cols) * rg;
        a.cols = a.x_stride = s.w->cols;
        a.wq[i] = u(s.w->q.data()), a.wd[i] = u(s.w->d.data()), a.y[i] = u(s.y), a.y_stride[i] = s.stride, a.rows[i] = s.w->rows;
        a.wg_end[i] = wgs += (s.w->rows + per - 1) / per;
    }
    return a;
}
struct Set {
    vm::GemvSetKA a{};
    uint32_t n = 0, wgs = 0, f = 0;
    void add(const float* x, V<Seg> s, uint32_t rg, bool act = false) {
        uint32_t w;
        a.g[n] = part(x, s, rg, w);
        if (act) a.g[n].accumulate = vegajet::ops::kGemvCrelu2;
        wgs += w;
        for (uint32_t i = n; i < vm::kSetGemvs; ++i) a.end[i] = wgs;
        ++n;
    }
    void go() { a.fend0 = wgs + f, a.m = 1; run("set", "vj_m5n_gemv_set", a, wgs + f); }
};
std::string mk_name(const char* n, uint32_t m, bool m3 = false) { return n + std::to_string(m <= 2 ? 2 : m3 && m == 3 ? 3 : 4); }
// M5N_ROUTER_SPLIT=1: --step-opts router-split, for 5 to 8 rows.
const bool router_split = getenv("M5N_ROUTER_SPLIT") != nullptr;
void run_stage2_lanes(uint32_t m, const vm::Stage2LanesKA& s, uint32_t wgs) {
    run("lanes", m > 4 ? "vj_m5n_stage2_lanes_m8" : "vj_m5n_stage2_lanes_m4", s, wgs);
}
struct FastSet {
    vm::GemvSetFastKA a{};
    uint32_t wgs = 0;
    FastSet(uint32_t m, uint32_t rg) { a.m = m, a.rg = rg; }
    vm::FastSeg& add(const Mat& w, const void* xq, const float* xd, float* y, uint32_t ys, uint32_t flags = 0) {
        wgs += vm::fast_wgs(w.rows, w.cols, a.rg);
        return a.seg[a.nseg++] = vm::FastSeg{w.q.data(), w.d.data(), static_cast<const int8_t*>(xq), xd, y, nullptr, nullptr, nullptr, w.rows, w.cols, ys, 0, wgs, flags};
    }
    void go() {
        if (router_split && a.m > 4 && a.router_wgs) {
            a.router_wgs *= 2;
            return run("split8", "vj_m5n_gemv_set_split_m" + std::to_string(a.m), a, a.gate_wgs + a.router_wgs + wgs);
        }
        const std::string name = a.m > 4 ? "vj_m5n_gemv_set_fast_m" + std::to_string(a.m > 6 ? 8 : 6) : mk_name("vj_m5n_gemv_set_fast_m", a.m, true);
        run(a.m > 4 ? "gemv_m8" : "gemv_m", name, a, a.gate_wgs + a.router_wgs + wgs);
    }
};

// Exchange cells: the two peers' values for one tile, as ar_cells of the peers would store them.
struct Cells {
    V<uint64_t> tx[3], rx[3];
    Cells() { for (int p = 0; p < 3; ++p) tx[p].assign(8 * 1024, 0), rx[p].assign(8 * 1024, 0); }
    void peer(int p, uint32_t tile, const float* v, uint32_t threads, uint32_t E, uint32_t tagv, uint32_t first = 0) {
        for (uint32_t i = 0; i < threads; ++i) {
            uint64_t c = uint64_t(tagv) << 48;
            for (uint32_t e = 0; e < E; ++e) {
                const _Float16 h = _Float16(v[i + e * threads]);
                uint16_t b;
                memcpy(&b, &h, 2);
                c |= uint64_t(b) << (16 * e);
            }
            rx[p][tile * 1024 + first + i] = c;
        }
    }
    void put(vm::AllreduceKA& a, uint32_t t) { for (int p = 0; p < 3; ++p) a.tx[p] = tx[p].data(), a.rx[p] = rx[p].data(); a.tag = t; }
};

// rows: chat and position of each row. lanes: the kernels for steps over several chats (their rings and caches per lane).
struct Row { uint32_t lane, pos; };
constexpr uint32_t kRing = 8 * NH * 704, kState = 8 * NH * 64 * 128;
vm::LaneRows lane_rows(const V<Row>& rows, uint32_t per_lane) {
    vm::LaneRows a{};
    a.m = uint32_t(rows.size()), a.lane_rows = per_lane;
    for (uint32_t t = 0; t < a.m; ++t) {
        a.row[t] = rows[t].pos | rows[t].lane << 16;
        if (t && rows[t].lane == rows[t - 1].lane) a.run[a.runs - 1] += 1u << 8;
        else a.run[a.runs++] = t | 1u << 8;
    }
    return a;
}
// The attention of a step over several chats, from the projections to its output, against one-token calls per row.
void attention(const V<Row>& rows, uint32_t me, uint32_t topk) {
    const uint32_t M = uint32_t(rows.size()), nh = me ? 5 : 6, K = nh * 256, L = 700, W = vm::kLaneMaxLanes;
    V<uint8_t> kv[2] = {V<uint8_t>(size_t(W) * L * mk::kKvRow)}, ik[2] = {V<uint8_t>(size_t(W) * L * mk::kIkeyRow)};
    const auto fill = [](V<uint8_t>& c, uint32_t row, uint32_t codes) {
        for (size_t i = 0; i < c.size(); ++i) if (i % row < codes) c[i] = uint8_t(rng());
        for (size_t i = codes; i + 4 <= c.size(); i += row) for (uint32_t j = 0; j < (row - codes) / 4; ++j) { const float f = 0.01f + 0.01f * fabsf(rf(1)); memcpy(&c[i + j * 4], &f, 4); }
    };
    fill(kv[0], mk::kKvRow, 512), fill(ik[0], mk::kIkeyRow, 128);
    kv[1] = kv[0], ik[1] = ik[0];
    const auto k = fv(M * 256), v = fv(M * 256), q = fv(M * K), ikf = fv(M * 128), iq = fv(M * 512), wp = fv(M * 4), w = fv(128), b = fv(128), wm = fv(M * 3072);
    uint32_t n = 0;
    for (const Row& r : rows) n = std::max(n, r.pos + 1);
    if (n > L) exit(3);
    const uint32_t nchunk = (std::min(n, topk) + 127) / 128;
    V<float> ikn[2], iw[2], score[2], part[2], stat[2], out[2], xd(M * K / 32), xd1(M * K / 32);
    V<uint8_t> qr[2], iqr[2];
    V<uint32_t> sel[2];
    V<int8_t> xq(M * K);
    for (int i = 0; i < 2; ++i)
        ikn[i].resize(M * 128), iw[i].resize(M * 4), score[i].resize(M * L), part[i].resize(M * nchunk * K), stat[i].resize(M * nchunk * nh * 2),
        out[i].resize(M * K), qr[i].resize(M * nh * mk::kQRow), iqr[i].resize(M * 4 * mk::kIkeyRow), sel[i].resize(M * mk::kAttnTopk);
    uint32_t sparse = 0;
    for (uint32_t t = 0; t < M; ++t) {
        const uint32_t pos = rows[t].pos, vis = pos + 1, nc = (std::min(vis, topk) + 127) / 128;
        uint8_t *kvl = &kv[0][size_t(rows[t].lane) * L * mk::kKvRow], *ikl = &ik[0][size_t(rows[t].lane) * L * mk::kIkeyRow];
        run("attn", "vj_m5n_layernorm", mk::LayerNormArgs{&ikf[t * 128], w.data(), b.data(), &ikn[0][t * 128], 128, 1e-6f}, 1);
        run("attn", "vj_m5n_kv_append", mk::KvAppendArgs{&k[t * 256], &v[t * 256], kvl, pos}, 4, 1, 64);
        run("attn", "vj_m5n_attn_q", mk::AttnQArgs{&q[t * K], &qr[0][t * nh * mk::kQRow]}, 2, nh, 64);
        run("attn", "vj_m5n_idx_prep", mk::IdxPrepArgs{&ikn[0][t * 128], &iq[t * 512], &wp[t * 4], ikl, &iqr[0][t * 4 * mk::kIkeyRow], &iw[0][t * 4], pos}, 1);
        if (vis > topk) {
            ++sparse;
            run("attn", "vj_m5n_idx_score", mk::IdxScoreArgs{ikl, &iqr[0][t * 4 * mk::kIkeyRow], &iw[0][t * 4], &score[0][t * L], pos, L}, 1, (vis + 63) / 64, 64);
            run("attn", "vj_m5n_idx_select", mk::IdxSelectArgs{&score[0][t * L], &sel[0][t * mk::kAttnTopk], pos, L, topk}, 1);
        }
        V<float> p(nc * K), st(nc * nh * 2);
        run("attn", "vj_m5n_attn_chunk", mk::AttnChunkArgs{&qr[0][t * nh * mk::kQRow], kvl, &sel[0][t * mk::kAttnTopk], p.data(), st.data(), pos, nh, nc, topk}, 1, nc);
        run("attn", "vj_m5n_attn_merge", mk::AttnMergeArgs{p.data(), st.data(), &out[0][t * K], pos, nh, nc, topk}, nh, 1);
        std::copy(p.begin(), p.end(), &part[0][t * nchunk * K]), std::copy(st.begin(), st.end(), &stat[0][t * nchunk * nh * 2]);
    }
    const vm::LaneRows lr = lane_rows(rows, L);
    vm::Stage1LanesKA s1{};
    s1.rows = lr;
    s1.s.ln = mk::LayerNormArgs{ikf.data(), w.data(), b.data(), ikn[1].data(), 128, 1e-6f}, s1.s.ln_wgs = M;
    s1.s.kv = mk::KvAppendArgs{k.data(), v.data(), kv[1].data(), 0};
    s1.s.q = mk::AttnQArgs{q.data(), qr[1].data()}, s1.s.attn_waves = M * (4 + 2 * nh);
    run("lanes", "vj_m5n_stage1_lanes", s1, M + (s1.s.attn_waves + 3) / 4);
    vm::Stage2LanesKA s2{};
    s2.rows = lr, s2.s.m = M, s2.s.rg = 2, s2.s.prep_wgs = M, s2.s.items = 1;
    s2.s.prep = mk::IdxPrepArgs{ikn[1].data(), iq.data(), wp.data(), ik[1].data(), iqr[1].data(), iw[1].data(), 0};
    run_stage2_lanes(M, s2, M);
    if (n > topk) {
        run("lanes", "vj_m5n_idx_score_lanes", vm::IdxScoreLanesKA{{ik[1].data(), iqr[1].data(), iw[1].data(), score[1].data(), 0, L}, lr}, M, (n + 63) / 64, 64);
        run("lanes", "vj_m5n_idx_select_lanes", vm::IdxSelectLanesKA{{score[1].data(), sel[1].data(), 0, L, topk}, lr}, M);
    }
    run("lanes", "vj_m5n_attn_chunk_lanes", vm::AttnChunkLanesKA{{qr[1].data(), kv[1].data(), sel[1].data(), part[1].data(), stat[1].data(), 0, nh, nchunk, topk}, lr}, M, nchunk);
    run("lanes", "vj_m5n_attn_merge_lanes", vm::AttnMergeLanesKA{{{part[1].data(), stat[1].data(), out[1].data(), 0, nh, nchunk, topk}, xq.data(), xd.data()}, lr}, nh, M);
    same("KV caches of all lanes", kv[0].data(), kv[1].data(), kv[0].size());
    same("indexer keys of all lanes", ik[0].data(), ik[1].data(), ik[0].size());
    if (sparse) same("selected keys", sel[0].data(), sel[1].data(), sel[0].size() * 4);
    // Rows with fewer chunks than the longest leave the rest untouched (zero) in both.
    same("attention chunks", part[0].data(), part[1].data(), part[0].size() * 4);
    same("attention chunk sums", stat[0].data(), stat[1].data(), stat[0].size() * 4);
    finite("attention output", out[0]);
    same("attention output", out[0].data(), out[1].data(), out[0].size() * 4);
    printf("%s attention: %u of %u rows sparse, %u chunks\n", tag.c_str(), sparse, M, nchunk);
}

int block(const V<Row>& rows, uint32_t me, bool lanes) {
    const uint32_t M = uint32_t(rows.size()), nlanes = lanes ? vm::kLaneMaxLanes : 1;
    tag = lanes ? "lanes" : "M " + std::to_string(M) + " pos " + std::to_string(rows[0].pos);
    if (lanes) for (const Row& r : rows) tag += " " + std::to_string(r.lane) + ":" + std::to_string(r.pos);
    tag += " rank " + std::to_string(me) + ":";
    const vm::LaneRows lr = lane_rows(rows, 0);
    const uint32_t hs = vm::kExpertHiddenSplit[me], Q8 = D + D / 32 * 4, dl = hs + kShare;
    uint32_t status = 0;
    // ---- state update, reads in both forms
    V<float> S[2], h[2], sc[2], h2[2], U = fv(M * D, 0.3f), g[3] = {fv(D), fv(D), fv(D)};
    S[0] = fv(M * 3 * D), S[1] = S[0];
    for (int i = 0; i < 2; ++i) h[i].resize(M * D), sc[i].resize(M * D), h2[i].resize(M * D);
    V<uint8_t> hq(M * Q8), scq(M * Q8), h2q(M * Q8);
    const auto mix = [&](float* s, const float* up, float* o0, uint8_t* q0, float* o1, uint8_t* q1) {
        vm::WriteMixKA a{};
        a.s = s, a.u = up, a.eps = 1e-5f, a.dim = D, a.nreads = o1 ? 2 : 1;
        for (int i = 0; i < 3; ++i) a.keep[i] = 0.9f + 0.1f * float(i), a.write[i] = 0.7f - 0.2f * float(i);
        a.read[0] = {g[0].data(), o0, {0.5f, 0.3f, -0.2f}, q0};
        if (o1) a.read[1] = {g[1].data(), o1, {0.1f, -0.6f, 0.4f}, q1};
        return a;
    };
    run("overlap_m", "vj_m5n_write_mix_fast_m", mix(S[1].data(), U.data(), h[1].data(), hq.data(), sc[1].data(), scq.data()), M, 1, 1024);
    for (uint32_t t = 0; t < M; ++t)
        run("glue", "vj_m5n_write_mix", mix(&S[0][t * 3 * D], &U[t * D], &h[0][t * D], nullptr, &sc[0][t * D], nullptr), 1, 1, 1024);
    same("write_mix streams", S[0].data(), S[1].data(), S[0].size() * 4);
    same("write_mix read 0", h[0].data(), h[1].data(), h[0].size() * 4);
    same("write_mix read 1", sc[0].data(), sc[1].data(), h[0].size() * 4);

    // ---- opening products, gates, router
    const uint32_t ps = NH * 768;
    const Mat wqkvo[4] = {mat(NH * 128, D), mat(NH * 384, D), mat(NH * 192, D), mat(NH * 64, D)}, latd = mat(768, D);
    const uint32_t at[4] = {0, NH * 128, NH * 512, NH * 704};
    V<uint16_t> gate(size_t(512) * D);
    for (auto& x : gate) { const float f = rf(0.02f); uint32_t b; memcpy(&b, &f, 4); x = uint16_t(b >> 16); }
    V<float> proj[2], z[2], lg[2], rec(M * NH * vm::kGdpRecElems);
    for (int i = 0; i < 2; ++i) proj[i].resize(M * ps), z[i].resize(M * 768), lg[i].resize(M * 512);
    const Mat wd = mat(NH, D), wb = mat(3 * NH, D);
    V<float> dt = fv(NH), ne = fv(NH), cw = fv(NH * 704 * 4), on = fv(NH * 64), conv[2], ring[2], mixv[2];
    for (auto& v : ne) v = -fabsf(v);
    conv[0] = fv(nlanes * kRing), conv[1] = conv[0], ring[0] = fv(size_t(nlanes) * kState, 0.01f), ring[1] = ring[0];
    for (auto& v : mixv) v.resize(M * NH * 64);
    const auto gdp = [&](int i, uint32_t t, uint32_t m) {
        vm::GdpKA a{};
        a.proj = u(&proj[i][t * ps]), a.x = u(&h[i][t * D]), a.w_decay = u(wd.q.data()), a.w_decay_d = u(wd.d.data());
        a.w_beta = u(wb.q.data()), a.w_beta_d = u(wb.d.data()), a.dt_bias = u(dt.data()), a.neg_exp_a = u(ne.data());
        a.conv_w = u(cw.data()), a.conv_ring = u(conv[i].data()), a.s_ring = u(ring[i].data()), a.o_norm = u(on.data());
        a.out = u(&mixv[i][t * NH * 64]), a.rec = u(rec.data());
        a.nh = NH, a.dim = D, a.proj_stride = ps, a.x_stride = D, a.out_stride = NH * 64, a.pos = rows[t].pos, a.m = m;
        if (i && lanes) a.pos = 12345;  // must come from the row table
        else a.conv_ring += uint64_t(rows[t].lane) * kRing * 4, a.s_ring += uint64_t(rows[t].lane) * kState * 4;
        return a;
    };
    for (uint32_t t = 0; t < M; ++t) {
        Set s;
        V<Seg> open;
        for (int i = 0; i < 4; ++i) open.push_back({&wqkvo[i], &proj[0][t * ps + at[i]], ps});
        s.add(&h[0][t * D], open, 7);
        s.add(&sc[0][t * D], {{&latd, &z[0][t * 768], 768}}, 4);
        s.a.f[0] = vm::FmvKA{reinterpret_cast<const float*>(gate.data()), &sc[0][t * D], &lg[0][t * 512], 512}, s.a.bf16[0] = 1, s.f = 128;
        s.go();
    }
    {
        FastSet s(M, 2);
        for (int i = 0; i < 4; ++i) s.add(wqkvo[i], hq.data(), nullptr, &proj[1][at[i]], ps);
        s.add(latd, scq.data(), nullptr, z[1].data(), 768);
        s.a.gdp = gdp(1, 0, M), s.a.gate_wgs = NH * (M > 4 ? 2 : 1);
        s.a.router = vm::FmvKA{reinterpret_cast<const float*>(gate.data()), sc[1].data(), lg[1].data(), 512}, s.a.router_wgs = 128;
        s.go();
    }
    finite("proj", proj[0]);
    same("open q/k/v/gate", proj[0].data(), proj[1].data(), proj[0].size() * 4);
    same("latent down", z[0].data(), z[1].data(), z[0].size() * 4);
    same("router logits", lg[0].data(), lg[1].data(), lg[0].size() * 4);

    // ---- stage 1: recurrence, router top 10, plan, activation quantization. Experts 0..15 only (they share items).
    V<float> bias = fv(512, 0.1f), rw[2], zs[2];
    for (uint32_t e = 16; e < 512; ++e) bias[e] -= 50;
    V<int8_t> zq[2];
    V<int32_t> ids[2];
    const uint32_t cap1 = mk::item_capacity(1), capM = mk::item_capacity(M);
    V<mk::Item> items1(M * cap1), itemsM(capM);
    V<uint32_t> ref1(M * 10), refM(M * 10), n1(M), nM(1);
    for (int i = 0; i < 2; ++i) rw[i].resize(M * 10), zs[i].resize(M * 24), zq[i].resize(M * 768), ids[i].resize(M * 10);
    for (uint32_t t = 0; t < M; ++t) {
        vm::Stage1KA s{};
        s.gdp = gdp(0, t, 1), s.gdp_wgs = NH * 4;
        s.router = mk::RouterArgs{&lg[0][t * 512], bias.data(), &ids[0][t * 10], &rw[0][t * 10], 3.16f, &items1[t * cap1], &ref1[t * 10], &n1[t]};
        s.quant = mk::QuantArgs{&z[0][t * 768], &zq[0][t * 768], &zs[0][t * 24], 768, 0, 1};
        s.moe_waves = 13;
        {  // --step-opts router-quick1
            vm::Stage1KA q = s;
            V<float> sr = ring[0], cr = conv[0], om(64 * NH * 8), w(10), zsc(24);
            V<int8_t> zc(768);
            V<int32_t> id(10);
            V<mk::Item> it(cap1);
            V<uint32_t> rf(10), nq(1);
            q.gdp.s_ring += u(sr.data()) - u(ring[0].data()), q.gdp.conv_ring += u(cr.data()) - u(conv[0].data()), q.gdp.out = u(om.data());
            q.router.ids = id.data(), q.router.w = w.data(), q.router.items = it.data(), q.router.tokref = rf.data(), q.router.nitems = nq.data();
            q.quant.q = zc.data(), q.quant.s = zsc.data();
            run("stage1_quick", "vj_m5n_stage1_quick", q, NH * 4 + 4);
            run("stage1", "vj_m5n_stage1", s, NH * 4 + 4);
            same("quick1: router ids", &ids[0][t * 10], id.data(), 40);
            same("quick1: router weights", &rw[0][t * 10], w.data(), 40);
            same("quick1: token places", &ref1[t * 10], rf.data(), 40);
            same("quick1: item count", &n1[t], nq.data(), 4);
            bool items = true;
            for (int i = 0; i < 10; ++i) items &= it[i].expert == items1[t * cap1 + i].expert && it[i].ntok == items1[t * cap1 + i].ntok && it[i].tok[0] == items1[t * cap1 + i].tok[0];
            const int want = 1, got = items;
            same("quick1: items", &want, &got, 4);
            same("quick1: input codes", &zq[0][t * 768], zc.data(), 768);
            same("quick1: input scales", &zs[0][t * 24], zsc.data(), 96);
            same("quick1: gdp out", &mixv[0][t * NH * 64], om.data(), NH * 64 * 4);
            same("quick1: gdp state", ring[0].data(), sr.data(), sr.size() * 4);
            same("quick1: gdp conv", conv[0].data(), cr.data(), cr.size() * 4);
        }
    }
    {
        vm::Stage1KA s{};
        s.gdp = gdp(1, 0, M), s.gdp_wgs = NH * 4;
        s.router = mk::RouterArgs{lg[1].data(), bias.data(), ids[1].data(), rw[1].data(), 3.16f, nullptr, nullptr, nullptr};
        s.plan = mk::PlanArgs{ids[1].data(), itemsM.data(), refM.data(), nM.data(), M};
        s.quant = mk::QuantArgs{z[1].data(), zq[1].data(), zs[1].data(), 768, 0, 1};
        s.moe_waves = M * 12;
        if (lanes) s.gdp_wgs *= lr.runs;
        if (lanes) {  // the other selection on copies of the state
            V<float> cr = conv[1], sr = ring[1], om(mixv[1].size()), w(M * 10), zsc(M * 24);
            V<int32_t> id(M * 10);
            V<int8_t> zc(M * 768);
            V<mk::Item> it(capM);
            V<uint32_t> rf2(M * 10), nq(1);
            vm::Stage1KA q = s;
            q.gdp.conv_ring = u(cr.data()), q.gdp.s_ring = u(sr.data()), q.gdp.out = u(om.data());
            q.router.ids = id.data(), q.router.w = w.data();
            q.plan = mk::PlanArgs{id.data(), it.data(), rf2.data(), nq.data(), M};
            q.quant = mk::QuantArgs{z[1].data(), zc.data(), zsc.data(), 768, 0, 1};
            run("wide", "vj_m5n_stage1_lanes_quick", vm::Stage1LanesKA{q, lr}, s.gdp_wgs + 1 + M * 3);
            same("quick: router ids", ids[0].data(), id.data(), id.size() * 4);
            same("quick: router weights", rw[0].data(), w.data(), w.size() * 4);
            same("quick: gdp out", mixv[0].data(), om.data(), om.size() * 4);
            same("quick: gdp state", ring[0].data(), sr.data(), sr.size() * 4);
            same("quick: gdp conv", conv[0].data(), cr.data(), cr.size() * 4);
            same("quick: input codes", zq[0].data(), zc.data(), zc.size());
            same("quick: input scales", zs[0].data(), zsc.data(), zsc.size() * 4);
        }
        if (lanes && router_split && M > 4) {
            uint32_t routed = 0;
            run("split8", "vj_m5n_stage1_lanes_split", vm::Stage1SplitKA{{s, lr}, &routed}, s.gdp_wgs + 2 + M * 3);
            const uint32_t two = 2;
            same("split: groups counted", &two, &routed, 4);
        } else if (lanes) run("lanes", "vj_m5n_stage1_lanes", vm::Stage1LanesKA{s, lr}, s.gdp_wgs + 1 + M * 3);
        else run("stage1_m", "vj_m5n_stage1_fast_m", s, NH * 4 + 1 + M * 3);
    }
    finite("gdp state", ring[0]);
    same("gdp state ring", ring[0].data(), ring[1].data(), ring[0].size() * 4);
    same("gdp conv ring", conv[0].data(), conv[1].data(), conv[0].size() * 4);
    same("gdp out", mixv[0].data(), mixv[1].data(), mixv[0].size() * 4);
    same("router ids", ids[0].data(), ids[1].data(), ids[0].size() * 4);
    same("router weights", rw[0].data(), rw[1].data(), rw[0].size() * 4);
    same("expert input codes", zq[0].data(), zq[1].data(), zq[0].size());
    same("expert input scales", zs[0].data(), zs[1].data(), zs[0].size() * 4);
    uint32_t used = 0, shared = 0;
    for (uint32_t i = 0; i < nM[0]; ++i) used += itemsM[i].ntok, shared += itemsM[i].ntok > 1;
    ++cases;
    if (used != M * 10 || !shared || nM[0] > capM) ++fails, printf("FAIL %s plan: %u items, %u uses\n", tag.c_str(), nM[0], used);

    // ---- stage 2: mixer output product and experts up
    const uint64_t stride = (uint64_t(hs) * 768 / 2 + ((uint64_t(hs) * 24 + 3) & ~3ull) + 255) / 256 * 256;
    V<uint8_t> w1(16 * stride), w2(16 * stride);
    for (auto* w : {&w1, &w2})
        for (uint64_t e = 0; e < 16; ++e)
            for (uint64_t i = 0; i < stride; ++i)
                (*w)[e * stride + i] = i < uint64_t(hs) * 384 ? uint8_t(rng()) : rng() % 9 ? uint8_t(118 + rng() % 6) : 0;
    const Mat wo = mat(D, 512);
    V<float> uu[2], hsc1(M * cap1 * 4 * hs / 32), hscM(capM * 4 * hs / 32);
    for (auto& v : uu) v.resize(M * (D + 768));
    V<int8_t> mh1(M * cap1 * 4 * hs), mhM(capM * 4 * hs);
    const uint32_t upw = (hs + 63) / 64;
    V<float> u1(M * D);
    for (uint32_t t = 0; t < M; ++t) {
        vm::Stage2KA s{};
        s.o = part(&mixv[0][t * 512], {{&wo, &u1[t * D], D}}, 4, s.o_wgs);
        s.o_norm = u(on.data()), s.items = cap1;
        s.up = mk::UpArgs{w1.data(), stride, &items1[t * cap1], &n1[t], &zq[0][t * 768], &zs[0][t * 24], &mh1[size_t(t) * cap1 * 4 * hs], &hsc1[size_t(t) * cap1 * 4 * hs / 32], hs};
        run("stage2", "vj_m5n_stage2", s, s.o_wgs + cap1 * upw);
    }
    {
        vm::Stage2FastKA s{};
        s.o = vm::FastSeg{wo.q.data(), wo.d.data(), reinterpret_cast<const int8_t*>(mixv[1].data()), nullptr, uu[1].data(), nullptr, nullptr, on.data(), D, 512, D, 0, 0, vm::kSegHNorm};
        s.o_wgs = vm::fast_wgs(D, 512, 2), s.items = capM, s.m = M, s.rg = 2;
        s.up = mk::UpArgs{w1.data(), stride, itemsM.data(), nM.data(), zq[1].data(), zs[1].data(), mhM.data(), hscM.data(), hs};
        if (lanes) run_stage2_lanes(M, vm::Stage2LanesKA{s, lr}, s.o_wgs + capM * upw);
        else run("overlap_m", mk_name("vj_m5n_stage2_fast_m", M), s, s.o_wgs + capM * upw);
    }
    finite("mixer out", u1);
    same("mixer output", u1.data(), uu[1].data(), u1.size() * 4);
    {  // the same product alone (blocks without experts)
        V<float> a(M * D), b(M * D);
        for (uint32_t t = 0; t < M; ++t) {
            uint32_t w;
            struct { GemvQ8FusedKA a; uint64_t n; } k{part(&mixv[0][t * 512], {{&wo, &a[t * D], D}}, 4, w), u(on.data())};
            run("gemv", "vj_gemv_q8_fused_hnorm", k, w);
        }
        FastSet s(M, 2);
        s.add(wo, mixv[1].data(), nullptr, b.data(), D, vm::kSegHNorm).o_norm = on.data();
        s.go();
        same("mixer output alone", a.data(), b.data(), a.size() * 4);
    }
    V<int8_t> e1, eM;
    V<float> f1, fM;
    for (uint32_t i = 0; i < M * 10; ++i) {
        const size_t a = (i / 10 * cap1 * 4 + ref1[i]) * size_t(hs), b = refM[i] * size_t(hs);
        e1.insert(e1.end(), &mh1[a], &mh1[a] + hs), eM.insert(eM.end(), &mhM[b], &mhM[b] + hs);
        f1.insert(f1.end(), &hsc1[a / 32], &hsc1[a / 32] + hs / 32), fM.insert(fM.end(), &hscM[b / 32], &hscM[b / 32] + hs / 32);
    }
    same("expert hidden codes", e1.data(), eM.data(), e1.size());
    same("expert hidden scales", f1.data(), fM.data(), f1.size() * 4);

    // ---- exchange of the mixer update beside experts down
    V<float> part1(M * cap1 * 4 * 768), partM(capM * 4 * 768), peer[2];
    for (auto& v : peer) v = fv(M * D, 0.2f);
    const uint32_t p0 = me == 0 ? 1 : 0, p1 = me == 2 ? 1 : 2;
    const auto ar = [&](float* x, Cells& c, uint32_t t) {
        vm::AllreduceKA a{};
        a.x = x, a.me = me, a.half = 1, a.status = &status;
        c.put(a, t);
        return a;
    };
    std::copy(uu[1].begin(), uu[1].begin() + M * D, uu[0].begin());
    V<float> S3[2] = {S[0], S[0]}, x1(M * (D + 768)), S4 = S[0], h3(M * D);
    V<uint8_t> h2q1(M * Q8);
    Cells cM;
    for (uint32_t t = 0; t < M; ++t) {
        cM.peer(int(p0), t, &peer[0][t * D], 1024, 3, 77), cM.peer(int(p1), t, &peer[1][t * D], 1024, 3, 77);
        Cells c;
        c.peer(int(p0), 0, &peer[0][t * D], 1024, 3, 5), c.peer(int(p1), 0, &peer[1][t * D], 1024, 3, 5);
        std::copy(&uu[0][t * D], &uu[0][t * D] + D, &x1[t * (D + 768)]);
        const vm::DownMixKA a{ar(&x1[t * (D + 768)], c, 5), mix(&S3[0][t * 3 * D], nullptr, &h2[0][t * D], &h2q1[t * Q8], nullptr, nullptr),
                              mk::DownArgs{w2.data(), stride, &items1[t * cap1], &n1[t], &mh1[size_t(t) * cap1 * 4 * hs], &hsc1[size_t(t) * cap1 * 4 * hs / 32], &part1[size_t(t) * cap1 * 4 * 768], hs, 1}, cap1};
        run("overlap", "vj_m5n_down_mix", a, 1 + cap1 * 3, 1, 1024);
    }
    {  // blocks without experts: the exchange alone
        V<float> x(uu[1].begin(), uu[1].begin() + M * D);
        V<uint8_t> q(M * Q8);
        const vm::MixFastKA a{ar(x.data(), cM, 77), mix(S4.data(), nullptr, h3.data(), q.data(), nullptr, nullptr)};
        run("overlap_m", "vj_m5n_ar_mix_fast_m", a, M, 1, 1024);
        const vm::DownMixFastKA b{ar(uu[1].data(), cM, 77), mix(S3[1].data(), nullptr, h2[1].data(), h2q.data(), nullptr, nullptr),
                                  mk::DownArgs{w2.data(), stride, itemsM.data(), nM.data(), mhM.data(), hscM.data(), partM.data(), hs, 1}, capM, M};
        run("overlap_m", "vj_m5n_down_mix_fast_m", b, M + capM * 3, 1, 1024);
        same("ar_mix_fast streams", S4.data(), S3[1].data(), S4.size() * 4);
        same("ar_mix_fast read", h3.data(), h2[1].data(), h3.size() * 4);
        same("ar_mix_fast read Q8", q.data(), h2q.data(), q.size());
        same("ar_mix_fast sum", x.data(), uu[1].data(), x.size() * 4);
    }
    same("down_mix streams", S3[0].data(), S3[1].data(), S4.size() * 4);
    same("down_mix read Q8", h2q1.data(), h2q.data(), h2q.size());  // up-wide1 reads the codes of the one-row launch
    same("down_mix read", h2[0].data(), h2[1].data(), h3.size() * 4);
    for (uint32_t t = 0; t < M; ++t) same("down_mix sum", &x1[t * (D + 768)], &uu[1][t * D], D * 4);
    V<float> d1, dM;
    for (uint32_t i = 0; i < M * 10; ++i) {
        const float *a = &part1[(i / 10 * cap1 * 4 + ref1[i]) * size_t(768)], *b = &partM[refM[i] * size_t(768)];
        d1.insert(d1.end(), a, a + 768), dM.insert(dM.end(), b, b + 768);
    }
    finite("experts down", d1);
    same("experts down", d1.data(), dM.data(), d1.size() * 4);

    // ---- exchange of the latent beside the shared up product, then the joint down product
    const Mat up = mat(hs, D), down = mat(D, dl);
    const V<float> gam = fv(768);
    V<float> hid[2], pl[2] = {fv(M * 768, 0.1f), fv(M * 768, 0.1f)}, hs8(M * dl / 32), out[2], latA(M * 256);
    V<int8_t> hq8(M * dl);
    for (int i = 0; i < 2; ++i) hid[i].resize(M * dl), out[i].resize(M * D);
    Cells lM;
    for (uint32_t t = 0; t < M; ++t) {
        for (int p = 0; p < 2; ++p) lM.peer(int(p ? p1 : p0), t, &pl[p][t * 768], 256, 3, 9);
        Cells c;
        for (int p = 0; p < 2; ++p) c.peer(int(p ? p1 : p0), 1, &pl[p][t * 768], 256, 3, 6);
        vm::UpLatKA l{};
        uint32_t w;
        l.up = part(&h2[0][t * D], {{&up, &hid[0][t * dl], hs}}, 4, w);
        l.ar = ar(&x1[t * (D + 768)], c, 6);
        l.red = mk::ReduceArgs{&part1[size_t(t) * cap1 * 4 * 768], &ref1[t * 10], &rw[0][t * 10], nullptr, 1};
        l.norm = mk::NormArgs{nullptr, gam.data(), &hid[0][t * dl + hs], 1, 1, 1e-5f};
        l.lat_first = me * kShare;
        {  // --step-opts up-wide1: the same row from the ready-made codes
            Cells o;
            for (int p = 0; p < 2; ++p) o.peer(int(p ? p1 : p0), 0, &pl[p][t * 768], 256, 3, 6);
            V<float> x(&x1[t * (D + 768)], &x1[t * (D + 768)] + D + 768), y(dl), yd(dl / 32);
            V<int8_t> yq(dl);
            const uint32_t g = vm::fast_wgs(hs, D, 8);
            vm::UpLatFastKA k{};
            k.up = vm::FastSeg{up.q.data(), up.d.data(), reinterpret_cast<int8_t*>(&h2q[t * Q8]), nullptr, y.data(), yq.data(), yd.data(), nullptr, hs, D, dl, dl, g, vm::kSegCrelu2};
            k.ar = ar(x.data(), o, 6), k.red = l.red, k.norm = l.norm, k.norm.out = &y[hs];
            k.lat_first = l.lat_first, k.m = 1, k.rg = 2;
            run("up_wide1", "vj_m5n_up_lat_wide_m1", k, 1 + g, 1, 1024);
            run("overlap", "vj_m5n_up_lat", l, 1 + w);
            same("wide1: hidden and latent", &hid[0][t * dl], y.data(), dl * 4);
            same("wide1: latent sum", &x1[t * (D + 768) + D], &x[D], 768 * 4);
        }
        // Attention blocks: a one-token step exchanges both sums in vj_m5n_ar_mix instead.
        Cells b;
        for (int p = 0; p < 2; ++p) b.peer(int(p ? p1 : p0), 0, &peer[p][t * D], 1024, 3, 8), b.peer(int(p ? p1 : p0), 1, &pl[p][t * 768], 768, 1, 8);
        V<float> x(D + 768), s(&S[0][t * 3 * D], &S[0][t * 3 * D] + 3 * D), r(D);
        std::copy(&u1[t * D], &u1[t * D] + D, x.begin());
        vm::ArMixKA k{ar(x.data(), b, 8), mix(s.data(), nullptr, r.data(), nullptr, nullptr, nullptr), l.red, l.norm, me * kShare, 1, dl};
        k.norm.out = &latA[t * 256];
        run("ar_mix", "vj_m5n_ar_mix", k, 2, 1, 1024);
        same("ar_mix read", r.data(), &h2[1][t * D], D * 4);
        same("ar_mix latent", &latA[t * 256], &hid[0][t * dl + hs], 256 * 4);
    }
    {
        vm::UpLatFastKA l{};
        const uint32_t w = vm::fast_wgs(hs, D, 8);
        l.up = vm::FastSeg{up.q.data(), up.d.data(), reinterpret_cast<int8_t*>(h2q.data()), nullptr, hid[1].data(), hq8.data(), hs8.data(), nullptr, hs, D, dl, dl, w, vm::kSegCrelu2 | vm::kSegQ8Out};
        l.ar = ar(uu[1].data(), lM, 9);
        l.red = mk::ReduceArgs{partM.data(), refM.data(), rw[1].data(), nullptr, 1};
        l.norm = mk::NormArgs{nullptr, gam.data(), &hid[1][hs], 1, M, 1e-5f};
        l.lat_first = me * kShare, l.m = M, l.rg = 8;
        const auto narrow = [&] {
            if (M > 4) run("lanes", "vj_m5n_up_lat_fast_m8", l, M + w);
            else run("overlap_m", mk_name("vj_m5n_up_lat_fast_m", M), l, M + w);
        };
        {
            Cells c;
            for (uint32_t t = 0; t < M; ++t) for (int p = 0; p < 2; ++p) c.peer(int(p ? p1 : p0), t / 4, &pl[p][t * 768], 256, 3, 9, t % 4 * 256);
            V<float> x = uu[1], hw(M * dl), hd(M * dl / 32);
            V<int8_t> hc(M * dl);
            vm::UpLatFastKA k = l;
            k.up.y = hw.data(), k.up.y_xq = hc.data(), k.up.y_xd = hd.data(), k.norm.out = &hw[hs];
            k.ar = ar(x.data(), c, 9), k.rg = 2;
            if (M > 4) run("rows8", M > 6 ? "vj_m5n_up_lat_wide_m8" : "vj_m5n_up_lat_wide_m6", k, (M + 3) / 4 + w, 1, 1024);
            else run("wide", "vj_m5n_up_lat_wide_m4", k, 1 + w, 1, 1024);
            narrow();
            same("wide: hidden and latent", hid[0].data(), hw.data(), hw.size() * 4);
            same("wide: codes", hq8.data(), hc.data(), hc.size());
            same("wide: scales", hs8.data(), hd.data(), hd.size() * 4);
            same("wide: latent sum", uu[1].data(), x.data(), x.size() * 4);
            for (uint32_t t = 0; t < M; ++t) for (uint32_t p : {p0, p1}) same("wide: cells sent", &lM.tx[p][t * 1024], &c.tx[p][t * 256], 256 * 8);
        }
        narrow();
    }
    finite("shared hidden", hid[0]);
    same("shared hidden and latent", hid[0].data(), hid[1].data(), hid[0].size() * 4);
    for (uint32_t t = 0; t < M; ++t) same("latent sum", &x1[t * (D + 768) + D], &uu[1][M * D + t * 768], 768 * 4);
    for (uint32_t t = 0; t < M; ++t) { Set s; s.add(&hid[0][t * dl], {{&down, &out[0][t * D], D}}, 4); s.go(); }
    { FastSet s(M, 2); s.add(down, hq8.data(), hs8.data(), out[1].data(), D); s.go(); }
    finite("ffn out", out[0]);
    same("ffn output", out[0].data(), out[1].data(), out[0].size() * 4);

    // ---- dense feed-forward block
    {
        const Mat du = mat(4096, D), dd = mat(512, 4096);
        V<float> a(M * 4096), b(M * 4096), s8(M * 128), o1(M * 512), o2(M * 512);
        V<int8_t> q(M * 4096);
        for (uint32_t t = 0; t < M; ++t) {
            Set s; s.add(&h2[0][t * D], {{&du, &a[t * 4096], 4096}}, 4, true); s.go();
            Set r; r.add(&a[t * 4096], {{&dd, &o1[t * 512], 512}}, 4); r.go();
        }
        FastSet s(M, 8);
        auto& e = s.add(du, h2q.data(), nullptr, b.data(), 4096, vm::kSegCrelu2 | vm::kSegQ8Out);
        e.y_xq = q.data(), e.y_xd = s8.data(), e.y_q_cols = 4096;
        s.go();
        FastSet r(M, 2); r.add(dd, q.data(), s8.data(), o2.data(), 512); r.go();
        same("dense hidden", a.data(), b.data(), a.size() * 4);
        same("dense output", o1.data(), o2.data(), o1.size() * 4);
    }
    // ---- attention output
    {
        const uint32_t nh = me ? 5 : 6, K = nh * 256, nchunk = 2;
        const Mat w = mat(600, K);
        const auto p = fv(M * nchunk * nh * 256, 3); auto st = fv(M * nchunk * nh * 2);
        for (size_t i = 1; i < st.size(); i += 2) st[i] = 1 + fabsf(st[i]);
        V<float> a(M * K), b(M * K), s8(M * K / 32), o1(M * 600), o2(M * 600);
        V<int8_t> q(M * K);
        const uint32_t ap = 200;  // both chunks hold keys
        run("overlap_m", "vj_m5n_attn_merge_q8", vm::AttnMergeQ8KA{{p.data(), st.data(), b.data(), ap, nh, nchunk, 2048}, q.data(), s8.data()}, nh, M);
        for (uint32_t t = 0; t < M; ++t) {
            run("attn", "vj_m5n_attn_merge", mk::AttnMergeArgs{&p[t * nchunk * nh * 256], &st[t * nchunk * nh * 2], &a[t * K], ap + t, nh, nchunk, 2048}, nh, 1);
            uint32_t g;
            const auto k = part(&a[t * K], {{&w, &o1[t * 600], 600}}, 4, g);
            run("gemv", "vj_gemv_q8_fused", k, g);
        }
        FastSet s(M, 2); s.add(w, q.data(), s8.data(), o2.data(), 600); s.go();
        same("attention merge", a.data(), b.data(), a.size() * 4);
        same("attention output", o1.data(), o2.data(), o1.size() * 4);
    }
    if (status) ++fails, printf("FAIL %s exchange timed out\n", tag.c_str());
    return fails;
}

// The two router selections on keys with many ties, equal rows, infinities and zeros of both signs.
int router() {
    tag = "router:";
    uint32_t ties = 0;
    for (uint32_t c = 0; c < 48; ++c) {
        const uint32_t M = c % 8 + 1;
        V<float> lg(M * 512), bias(512), w[2], z = fv(M * 768);
        const int levels = c < 8 ? 1 : c < 24 ? 3 : c < 40 ? 40 : 100000;
        for (auto& v : lg) v = float(int(rng() % uint32_t(levels)) - levels / 2) * (8.0f / float(levels));
        for (auto& v : bias) v = c & 8 ? 0.0f : float(rng() % 3) * 0.25f - 0.25f;
        if (c >= 40) for (auto& v : lg) { const uint32_t r = rng() % 40; if (r < 4) v = r == 0 ? INFINITY : r == 1 ? -INFINITY : r == 2 ? 200.0f : -200.0f; }
        if (c % 5 == 4) for (uint32_t e = 0; e < 512; ++e) bias[e] = -1.0f / (1.0f + expf(-lg[e]));  // all keys zero in row 0
        V<int32_t> ids[2];
        V<float> zs(M * 24);
        V<int8_t> zq(M * 768);
        V<mk::Item> it(mk::item_capacity(M));
        V<uint32_t> ref(M * 10), n(1);
        for (int i = 0; i < 2; ++i) {
            ids[i].resize(M * 10), w[i].resize(M * 10);
            vm::Stage1LanesKA k{};
            k.s.router = mk::RouterArgs{lg.data(), bias.data(), ids[i].data(), w[i].data(), 3.16f, nullptr, nullptr, nullptr};
            k.s.plan = mk::PlanArgs{ids[i].data(), it.data(), ref.data(), n.data(), M};
            k.s.quant = mk::QuantArgs{z.data(), zq.data(), zs.data(), 768, 0, 1};
            k.s.moe_waves = M * 12;
            run(i ? "wide" : "lanes", i ? "vj_m5n_stage1_lanes_quick" : "vj_m5n_stage1_lanes", k, 1 + M * 3);
        }
        for (uint32_t t = 0; t < M; ++t) {  // and against a plain sort
            V<uint32_t> o(512);
            V<float> key(512);
            for (uint32_t e = 0; e < 512; ++e) o[e] = e, key[e] = 1.0f / (1.0f + expf(-lg[t * 512 + e])) + bias[e];
            std::stable_sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return key[a] > key[b]; });
            ties += key[o[9]] == key[o[10]];
            ++cases;
            for (uint32_t i = 0; i < 10; ++i) if (uint32_t(ids[1][t * 10 + i]) != o[i]) { ++fails, printf("FAIL router case %u row %u pick %u\n", c, t, i); break; }
        }
        ++cases;
        if (memcmp(ids[0].data(), ids[1].data(), ids[0].size() * 4) || memcmp(w[0].data(), w[1].data(), w[0].size() * 4)) ++fails, printf("FAIL router case %u: the two forms differ\n", c);
    }
    printf("router: %u rows with a tie at the last pick\n", ties);
    return fails;
}

int draft_head() {
    tag = "draft head:";
    const Mat w = mat(9632, D);  // three strides of the screen and a part
    int hit = 0, hit2 = 0, n = 0;
    V<uint32_t> bits(w.rows * 96), cand(vm::kDraftCands);
    V<uint16_t> scale(w.rows * 24);
    run("draft_head", "vj_m5n_draft_pack_1bit", vm::DraftPackKA{w.q.data(), w.d.data(), bits.data(), scale.data(), w.rows}, w.rows);
    for (int c = 0; c < 4; ++c) {
        // Mostly noise plus a share of one row, as a real hidden state leans towards its token.
        V<float> x = fv(D), full(w.rows), got(vm::kDraftCands);
        const uint32_t to = rng() % w.rows;
        for (uint32_t i = 0; i < D; ++i) { _Float16 d; memcpy(&d, &w.d[to * 96 + i / 32], 2); x[i] += float(w.q[size_t(to) * D + i]) * float(d) * 4.0f; }
        uint32_t g;
        const auto k = part(x.data(), {{&w, full.data(), w.rows}}, 4, g);
        run("gemv", "vj_gemv_q8_fused", k, g);
        run("draft_head", "vj_m5n_draft_1bit_screen", vm::DraftScreenKA{bits.data(), scale.data(), x.data(), cand.data(), w.rows}, vm::kDraftScreenWgs);
        if (c == 3) cand[5] = 0xFFFFFFFFu;
        run("draft_head", "vj_m5n_draft_rerank_q8", vm::DraftRerankKA{w.q.data(), w.d.data(), x.data(), cand.data(), got.data()}, vm::kDraftCands / 4);
        V<float> want(vm::kDraftCands);
        for (size_t i = 0; i < want.size(); ++i) want[i] = cand[i] == 0xFFFFFFFFu ? -INFINITY : full[cand[i]];
        same("candidate logits", want.data(), got.data(), want.size() * 4);
        V<uint32_t> s(cand); std::sort(s.begin(), s.end());
        ++cases;
        if (std::adjacent_find(s.begin(), s.end()) != s.end()) ++fails, printf("FAIL a candidate twice\n");
        uint32_t out[4], base = 1000;
        run("draft_head", "vj_m5n_draft_cand_top2", vm::DraftTop2KA{cand.data(), got.data(), out, base}, 1, 1, 64);
        V<uint32_t> o(vm::kDraftCands);
        for (uint32_t i = 0; i < o.size(); ++i) o[i] = i;
        std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return want[a] != want[b] ? want[a] > want[b] : cand[a] < cand[b]; });
        const uint32_t exp[4] = {0, base + cand[o[0]], 0, base + cand[o[1]]};
        ++cases;
        if (memcmp(&out[0], &want[o[0]], 4) || memcmp(&out[2], &want[o[1]], 4) || out[1] != exp[1] || out[3] != exp[3]) ++fails, printf("FAIL top two\n");
        uint32_t b0 = 0, b1 = 1;
        if (full[1] > full[0]) std::swap(b0, b1);
        for (uint32_t i = 2; i < w.rows; ++i) if (full[i] > full[b0]) b1 = b0, b0 = i; else if (full[i] > full[b1]) b1 = i;
        ++n, hit += out[1] == base + b0, hit2 += out[3] == base + b1;
    }
    printf("draft head: best row found %d of %d, second %d (random rows)\n", hit, n, hit2);
    return fails;
}

int main(int, char** v) {
    dir = v[1];
    const uint32_t m = uint32_t(atoi(v[2]));
    if (!strcmp(v[2], "lanes")) {  // main LIBDIR lanes RANK TOPK lane:position[:rows] ..
        V<Row> rows;
        for (char** a = v + 5; *a; ++a) {
            uint32_t lane, pos, n = 1;
            if (sscanf(*a, "%u:%u:%u", &lane, &pos, &n) < 2) return 2;
            for (uint32_t i = 0; i < n; ++i) rows.push_back({lane, pos + i});
        }
        if (rows.empty() || rows.size() > vm::kLaneMaxRows) return 2;
        block(rows, uint32_t(atoi(v[3])), true);
        attention(rows, uint32_t(atoi(v[3])), uint32_t(atoi(v[4])));
    } else if (!strcmp(v[2], "router")) {
        router();
    } else if (m) {
        V<Row> rows;
        for (uint32_t t = 0; t < m; ++t) rows.push_back({0, uint32_t(atoi(v[3])) + t});
        block(rows, uint32_t(atoi(v[4])), false);
    } else draft_head();
    printf("%s %d comparisons, %d failed\n", tag.c_str(), cases, fails);
    return fails != 0;
}
