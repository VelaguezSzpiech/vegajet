// SPDX-License-Identifier: AGPL-3.0-only
// W87 Lane 4: bit-exact CPU parity of DS41 top-2 tree verify (VJ_DS41_VERIFY_TREE=1) against serial M=1.
//
// A 2-layer DS41-shaped model (D=512 latent, 2 heads, FP8 window ring of 128 x 528 B, CSA ratio-4 softmax-gated
// pool + FP4 compressed rows, W72 identity selection, Engram 3-gram embedding, greedy head) is decoded twice:
//   serial : one token per step with the production LINEAR kernels at M=1 (vj_ds41_cpu_rope_ring_fused +
//            vj_ds41_verify_csa_splitkv_m/_reduce_m on grid.z=1, scalar pool/fp4)
//   tree   : the M=5/M=6 top-2 tree with the TREE kernels compiled from the same sources under the CPU
//            emulation shim (vj_ds41_verify_rope_ring_tree_m, vj_ds41_verify_csa_splitkv_tree_m/_reduce_tree_m),
//            the pool/fp4 tree addressing of vj_ds41_pool_tree_m / vj_ds41_fp4_row_fast_tree_m, host
//            acceptance (ds41tree::accept) and the winning-path commit (ds41tree::commit_cpu).
// Every step forces one branch outcome (root-only, A depth 1/2/3, B depth 1/2) by building the draft from
// the serial greedy sequence. Checks, all bitwise: emitted tokens, the f32 logits of every accepted row and
// of the bonus row, and the complete live state (window ring, pool ring, compressed rows) after commit.
// A negative control (wrong ancestor masks) must break parity.
//
// Build (standalone): g++ -std=c++20 -O2 -pthread -ffp-contract=off -I . tests/test_ds41_verify_tree_cpu.cpp
#include "tests/ds41_olora_emu_shim.h"
#define VJ_DS41_CSA_CPU_EMU 1
#define VJ_TREE_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using csa_gci32 = const int32_t;
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
float csa_e4m3_scaled8(uint32_t c) { return vj_csa::e4m3_dec(uint8_t(c)) * (1.0f / 256.0f); }
float csa_exp_le0(float f) { return f < -87.0f ? 0.0f : std::exp(f); }
void csa_load_row8(csa_gcu8* row, bool win, uint32_t lane, const float* e4, const float* e2, float* kv) {
    const float s = win ? vj_csa::e8m0_dec(row[512u + lane / 4u]) : vj_csa::e4m3_dec(row[256u + lane / 2u]);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t d = lane * 8u + k;
        kv[k] = (win ? e4[row[d]] * 256.0f : e2[(row[d / 2u] >> (4u * (d & 1u))) & 15u]) * s;
    }
}
}  // namespace
namespace vjmla {
float wave_sum64(float v) {
    static VjEmuBarrier b0(64), b1(64), b2(64), b3(64);
    VjEmuBarrier* const bar[] = {&b0, &b1, &b2, &b3};
    const uint32_t t = threadIdx.x, lane = t & 63u;
    auto& b = *bar[t / 64u];
    vj_emu_shfl[t] = v;
    b.wait();
    if (!lane) {
        float* p = vj_emu_shfl + t;
        for (uint32_t mask : {16u, 8u, 4u, 2u, 1u, 32u})
            for (uint32_t i = 0; i < 64; ++i)
                if (!(i & mask)) {
                    const float x = p[i], y = p[i ^ mask];
                    p[i] = x + y;
                    p[i ^ mask] = y + x;
                }
    }
    b.wait();
    const float sum = vj_emu_shfl[t];
    b.wait();
    return sum;
}
}  // namespace vjmla
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "ops/kernels/vj_ds41_csa_attn_ultra.hiph"
#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"
#include "ops/kernels/vj_ds41_verify_rope_ring_m.hiph"
#include "core/ds41_verify_tree.hpp"

namespace {
using namespace vjds41verifyattn;
namespace tr = vegajet::ds41tree;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

constexpr uint32_t kV = 40, kD = 512, kH = 2, kL = 2, kR = 4, kNg = 3, kEng = 61, kMaxCmp = 128, kWph = 2;
constexpr float kEps = 1e-6f;
uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }

struct Rng {
    uint64_t s;
    float next() {  // deterministic, exactly representable
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return float(int32_t(s >> 40) % 2001 - 1000) / 1000.0f;
    }
};
struct Weights {
    std::vector<float> emb, eng, head, norm;
    std::array<std::vector<float>, kL> wkv, wq, wv, wg, wo;
    std::array<float, 32> freq{};
    std::array<float, kH> sink{};
    explicit Weights(uint64_t seed) {
        Rng r{seed};
        const auto fill = [&](std::vector<float>& v, size_t n, float s) { v.resize(n); for (auto& x : v) x = r.next() * s; };
        fill(emb, size_t(kV) * kD, 1.0f);
        fill(eng, size_t(kEng) * kD, 0.25f);
        fill(head, size_t(kV) * kD, 0.08f);
        fill(norm, kD, 1.0f);
        for (auto& x : norm) x = 1.0f + 0.25f * x;
        for (uint32_t l = 0; l < kL; ++l) {
            fill(wkv[l], size_t(kD) * kD, 0.09f);
            fill(wq[l], size_t(kH) * kD * kD, 0.09f);
            fill(wv[l], size_t(kD) * kD, 0.09f);
            fill(wg[l], size_t(kD) * kD, 0.20f);
            fill(wo[l], size_t(kD) * kH * kD, 0.05f);
        }
        for (uint32_t j = 0; j < 32; ++j) freq[j] = 0.7f / float(j + 1);
        sink = {-0.4f, 0.3f};
    }
};
void gemv(const std::vector<float>& w, const float* x, float* y, uint32_t rows, uint32_t cols) {
    for (uint32_t i = 0; i < rows; ++i) {
        float acc = 0.0f;
        const float* wr = w.data() + size_t(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) acc += wr[j] * x[j];
        y[i] = acc;
    }
}
float bf16_to_f32(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }

// Engram: 3-gram over (token at pos, pos-1, pos-2); -1 = before sequence start.
void embed(const Weights& w, const int32_t* ctx, float* h) {
    uint64_t key = 1469598103934665603ull;
    for (uint32_t s = 0; s < kNg; ++s) key = (key ^ uint64_t(uint32_t(ctx[s] + 2))) * 1099511628211ull;
    const float* e = w.emb.data() + size_t(ctx[0]) * kD;
    const float* g = w.eng.data() + size_t(key % kEng) * kD;
    for (uint32_t d = 0; d < kD; ++d) h[d] = e[d] + g[d];
}

struct Layer {
    std::vector<uint8_t> ring = std::vector<uint8_t>(kSlots * kWinBytes, 0);
    std::vector<float> pool = std::vector<float>(kR * 2 * kD, 0.0f);
    std::vector<uint8_t> cmp = std::vector<uint8_t>(kMaxCmp * 288, 0);
    bool operator==(const Layer& o) const { return ring == o.ring && pool == o.pool && cmp == o.cmp; }
};
using State = std::array<Layer, kL>;

struct Rows {  // per-row activations for M rows
    uint32_t M;
    std::vector<float> h, kv, q, v, g, lat, att;
    std::vector<uint32_t> out;
    std::vector<int32_t> sel;
    explicit Rows(uint32_t m) : M(m), h(m * kD), kv(m * kD), q(m * kH * kD), v(m * kD), g(m * kD), lat(m * kD),
                                att(m * kH * kD), out(m * kH * kD / 2), sel(m * 512) {
        for (uint32_t r = 0; r < m; ++r)
            for (uint32_t j = 0; j < 512; ++j) sel[r * 512 + j] = int32_t(j);  // W72 identity selection
    }
};
vjds41spec::MlaLatentArgs csa_args(const Weights& w, Layer& L, Rows& R, uint32_t pos, uint32_t* status,
                                   std::vector<CsaPartial>& scratch) {
    vjds41spec::MlaLatentArgs a{};
    a.qh = va(R.q.data()); a.win = va(L.ring.data()); a.cmp = va(L.cmp.data()); a.sel = va(R.sel.data());
    a.sink = va(w.sink.data()); a.rope = va(w.freq.data()); a.oq = va(R.out.data()); a.status = va(status);
    a.os = va(scratch.data());
    a.pos = pos; a.heads = kH; a.lat = kD; a.rope_dim = 64; a.win_slots = kSlots; a.n_sel = 512; a.pad = kR;
    a.win_stride = kWinBytes; a.cmp_stride = 288; a.softmax_scale = 0.04419417382415922f;
    a.flags = vjds41spec::kMlaFlagBf16Out; a.window = kSlots;
    return a;
}
void finish_layer(const Weights& w, uint32_t l, Rows& R) {
    for (uint32_t m = 0; m < R.M; ++m) {
        float o[kH * kD], y[kD];
        for (uint32_t i = 0; i < kH * kD / 2; ++i) {
            const uint32_t p = R.out[m * kH * kD / 2 + i];
            o[2 * i] = bf16_to_f32(uint16_t(p));
            o[2 * i + 1] = bf16_to_f32(uint16_t(p >> 16));
        }
        gemv(w.wo[l], o, y, kD, kH * kD);
        for (uint32_t d = 0; d < kD; ++d) R.h[m * kD + d] += y[d];
    }
}
void project(const Weights& w, uint32_t l, Rows& R) {
    for (uint32_t m = 0; m < R.M; ++m) {
        const float* h = R.h.data() + m * kD;
        gemv(w.wkv[l], h, R.kv.data() + m * kD, kD, kD);
        gemv(w.wq[l], h, R.q.data() + m * kH * kD, kH * kD, kD);
        gemv(w.wv[l], h, R.v.data() + m * kD, kD, kD);
        gemv(w.wg[l], h, R.g.data() + m * kD, kD, kD);
    }
}
void logits_of(const Weights& w, const float* h, float* lg) { gemv(w.head, h, lg, kV, kD); }
int32_t argmax(const float* lg) {
    int32_t best = 0;
    for (uint32_t i = 1; i < kV; ++i) if (lg[i] > lg[best]) best = int32_t(i);
    return best;
}
vjds41spec::RopeRingFusedArgs ring_args(const Weights& w, Layer& L, Rows& R) {
    vjds41spec::RopeRingFusedArgs r{};
    r.rope.n = 2;
    r.rope.x[0] = va(R.q.data()); r.rope.rows[0] = kH; r.rope.dim[0] = kD;
    r.rope.x[1] = va(R.kv.data()); r.rope.rows[1] = 1; r.rope.dim[1] = kD;
    for (uint32_t t = 0; t < 2; ++t) { r.rope.table[t] = va(w.freq.data()); r.rope.sign[t] = 1; }
    r.ring_dst = va(L.ring.data()); r.m = 1; r.D = kD; r.ring_slots = kSlots; r.fmt = 1; r.ring_task = 1;
    return r;
}

// ---------------------------------------------------------------- serial M=1 (linear production kernels)
uint32_t g_linear_checks = 0;
// cross_check: also run the production linear Split-KV kernels (grid.z = 1) and require identical BF16 rows.
void serial_step(const Weights& w, State& S, const std::vector<int32_t>& seq, uint32_t pos, float* lg,
                 bool cross_check) {
    Rows R(1);
    int32_t ctx[kNg];
    for (uint32_t s = 0; s < kNg; ++s) ctx[s] = pos >= s ? seq[pos - s] : -1;
    embed(w, ctx, R.h.data());
    for (uint32_t l = 0; l < kL; ++l) {
        Layer& L = S[l];
        project(w, l, R);
        vj_ds41_cpu_pool(R.v.data(), R.g.data(), w.norm.data(), L.pool.data(), R.lat.data(), pos, kR, kD, kEps);
        if ((pos + 1) % kR == 0) vj_ds41_cpu_fp4_row(R.lat.data(), L.cmp.data() + (pos / kR) * 288, 1, kD, 1, 288);
        auto rr = ring_args(w, L, R);
        rr.start_pos = rr.rope.pos[0] = rr.rope.pos[1] = pos;
        CHECK(vj_ds41_cpu_rope_ring_fused(rr) == 0);
        uint32_t status = 0;
        std::vector<CsaPartial> scratch(kH * kWph);
        // Scalar M=1 reference (pos < 128: one split, else wph splits; the exact verify boundaries).
        CHECK(vj_ds41_cpu_csa_attn_split(csa_args(w, L, R, pos, &status, scratch), pos < kSlots ? 1u : kWph, nullptr) == 0);
        CHECK(status == 0);
        if (cross_check) {
            const auto scalar = R.out;
            std::fill(R.out.begin(), R.out.end(), 0x7f801234u);
            CsaSplitKvMArgs sk{};
            sk.attn = CsaAttnMArgs{csa_args(w, L, R, pos, &status, scratch), 0, kH * kD * 4, kH * kD * 2, 512 * 4, 0};
            sk.wph = kWph;
            vj_emu_launch(dim3(kH, kWph, 1), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_m(sk); });
            vj_emu_launch(dim3(kH, 1, 1), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_reduce_m(sk); });
            CHECK(status == 0 && R.out == scalar);
            ++g_linear_checks;
        }
        finish_layer(w, l, R);
    }
    logits_of(w, R.h.data(), lg);
}

// ---------------------------------------------------------------- tree verify (tree kernels + host logic)
struct Scratch {
    std::vector<uint8_t> win = std::vector<uint8_t>(vjds41tree::kMaxRows * kWinBytes, 0);
    std::vector<float> state = std::vector<float>(vjds41tree::kMaxRows * 2 * kD, 0.0f);
    std::vector<float> gather = std::vector<float>(vjds41tree::kMaxRows * kR * 2 * kD, 0.0f);
    std::vector<uint8_t> cmp = std::vector<uint8_t>(vjds41tree::kMaxRows * 288, 0);
};
// Host mirror of vj_ds41_pool_tree_m: identical addressing (vjds41tree::pool_src), scalar pool body.
void pool_tree(const Weights& w, Layer& L, Scratch& X, Rows& R, uint32_t pos0, uint64_t anc) {
    vjidx::TreeIdxArgs p{};
    p.rows.base[3] = va(L.pool.data()); p.rows.param[0] = R.M; p.rows.param[1] = kR; p.rows.param[2] = kD;
    p.rows.pos0 = pos0; p.anc = anc; p.tree = va(X.state.data()); p.tree_stride = 8 * kD; p.gather = va(X.gather.data());
    const uint64_t state = 8ull * kD;
    for (uint32_t m = 0; m < R.M; ++m) {
        const uint32_t d = vjds41tree::depth(anc, m), pos = pos0 + d, slot = pos % kR;
        uint64_t pool = va(L.pool.data());
        const bool done = (pos + 1) % kR == 0;
        if (d) {
            if (done) {
                pool = p.gather + uint64_t(m) * kR * state;
                for (uint32_t s = 0; s < kR; ++s)
                    if (s != slot) std::memcpy(reinterpret_cast<void*>(pool + s * state),
                                               reinterpret_cast<const void*>(vjds41tree::pool_src(p, m, s)), state);
            } else {
                pool = p.tree + uint64_t(m) * p.tree_stride - uint64_t(slot) * state;
            }
        }
        vj_ds41_cpu_pool(R.v.data() + m * kD, R.g.data() + m * kD, w.norm.data(), reinterpret_cast<float*>(pool),
                         R.lat.data() + m * kD, pos, kR, kD, kEps);
        if (d && done)
            std::memcpy(reinterpret_cast<void*>(p.tree + uint64_t(m) * p.tree_stride),
                        reinterpret_cast<const void*>(pool + slot * state), state);
    }
}
// Host mirror of vj_ds41_fp4_row_fast_tree_m.
void fp4_tree(Layer& L, Scratch& X, Rows& R, uint32_t pos0, uint64_t anc) {
    for (uint32_t m = 0; m < R.M; ++m) {
        const uint32_t d = vjds41tree::depth(anc, m), pos = pos0 + d;
        if ((pos + 1) % kR) continue;
        uint8_t* dst = d ? X.cmp.data() + m * 288 : L.cmp.data() + (pos / kR) * 288;
        vj_ds41_cpu_fp4_row(R.lat.data() + m * kD, dst, 1, kD, 1, 288);
    }
}
std::vector<vjds41tree::CommitEntry> commit_table(State& S, std::array<Scratch, kL>& X) {
    std::vector<vjds41tree::CommitEntry> t;
    for (uint32_t l = 0; l < kL; ++l) {
        vjds41tree::CommitEntry win{va(S[l].ring.data()), va(X[l].win.data()), 0, kSlots, kWinBytes, kWinBytes, kWinBytes, {}};
        vjds41tree::CommitEntry pool{va(S[l].pool.data()), va(X[l].state.data()), 0, kR, 8 * kD, 8 * kD, 8 * kD, {}};
        vjds41tree::CommitEntry cmp{va(S[l].cmp.data()), va(X[l].cmp.data()), 1, kR, 288, 288, 288, {}};
        t.push_back(win); t.push_back(pool); t.push_back(cmp);
    }
    return t;
}
// One tree pass over tree `T` at pos0; writes logits for every physical row.
void tree_pass(const Weights& w, State& S, std::array<Scratch, kL>& X, const std::vector<int32_t>& seq,
               uint32_t pos0, const tr::Tree& T, uint64_t anc, std::vector<float>& lg) {
    Rows R(T.M);
    for (uint32_t m = 0; m < T.M; ++m) {
        int32_t ctx[kNg];
        tr::engram_context(T, m, pos0, kNg, [&](uint32_t p) { return seq[p]; }, ctx);
        embed(w, ctx, R.h.data() + m * kD);
    }
    for (uint32_t l = 0; l < kL; ++l) {
        Layer& L = S[l];
        project(w, l, R);
        pool_tree(w, L, X[l], R, pos0, anc);
        fp4_tree(L, X[l], R, pos0, anc);
        vjds41tree::RopeRingTreeArgs ra{};
        ra.rope.ring = ring_args(w, L, R);
        ra.rope.ring.start_pos = pos0;
        ra.rope.x_stride[0] = kH * kD * 4;
        ra.rope.x_stride[1] = kD * 4;
        ra.tree_win = va(X[l].win.data());
        ra.anc = anc;
        vj_emu_launch(dim3(2, 1, T.M), dim3(256), true, [&] { vj_ds41_verify_rope_ring_tree_m12(ra); });
        uint32_t status = 0;
        std::vector<CsaPartial> scratch(T.M * kH * kWph);
        vjds41tree::CsaTreeArgs ca{};
        ca.split.attn = CsaAttnMArgs{csa_args(w, L, R, pos0, &status, scratch), 0, kH * kD * 4, kH * kD * 2, 512 * 4, 0};
        ca.split.wph = kWph;
        ca.anc = anc; ca.tree_win = va(X[l].win.data()); ca.tree_cmp = va(X[l].cmp.data());
        vj_emu_launch(dim3(kH, kWph, T.M), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_tree_m(ca); });
        vj_emu_launch(dim3(kH, 1, T.M), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_reduce_tree_m(ca); });
        CHECK(status == 0);
        finish_layer(w, l, R);
    }
    lg.assign(T.M * kV, 0.0f);
    for (uint32_t m = 0; m < T.M; ++m) logits_of(w, R.h.data() + m * kD, lg.data() + m * kV);
}

enum Outcome { RootOnly, A1, A2, A3, B1, B2, kOutcomes };
const char* kName[] = {"root-only", "branch-A depth 1", "branch-A depth 2", "branch-A depth 3",
                       "branch-B depth 1", "branch-B depth 2"};
int32_t wrong(int32_t g, int32_t avoid) {
    int32_t x = (g + 7) % int32_t(kV);
    if (x == avoid) x = (x + 5) % int32_t(kV);
    if (x == g) x = (x + 3) % int32_t(kV);
    return x;
}
// Draft that forces outcome `o` given the true greedy continuation g[1..4] after root.
tr::Tree forced_tree(tr::Shape shape, Outcome o, int32_t root, const int32_t* g) {
    std::array<int32_t, 3> a{};
    int32_t b1, b2;
    switch (o) {
    case RootOnly: a = {wrong(g[1], -1), g[2], g[3]}; b1 = wrong(g[1], a[0]); b2 = g[2]; break;
    case A1: a = {g[1], wrong(g[2], -1), g[3]}; b1 = wrong(g[1], g[1]); b2 = g[2]; break;
    case A2: a = {g[1], g[2], wrong(g[3], -1)}; b1 = wrong(g[1], g[1]); b2 = g[2]; break;
    case A3: a = {g[1], g[2], g[3]}; b1 = wrong(g[1], g[1]); b2 = g[2]; break;
    case B1: a = {wrong(g[1], -1), g[2], g[3]}; b1 = g[1]; b2 = wrong(g[2], -1); break;
    default: a = {wrong(g[1], -1), g[2], g[3]}; b1 = g[1]; b2 = g[2]; break;
    }
    return tr::make_top2(shape, root, a, b1, b2);
}
uint32_t expected_accept(tr::Shape shape, Outcome o) {
    switch (o) {
    case RootOnly: return 0;
    case A1: case B1: return 1;
    case A2: case B2: return 2;
    default: return shape == tr::Shape::Top2M6 ? 3 : 2;
    }
}

struct Stats { uint32_t steps = 0, emitted = 0, compared_rows = 0, state_checks = 0, outcome[kOutcomes] = {}; };

void run(const Weights& w, tr::Shape shape, uint32_t prompt, uint32_t total, Stats& st, bool cross_check) {
    // Reference: serial M=1 greedy decode, keeping the live state before every position.
    std::vector<int32_t> seq(total + 8);
    for (uint32_t p = 0; p < prompt; ++p) seq[p] = int32_t((p * 17u + 5u) % kV);
    std::vector<State> before(total + 1);
    std::vector<std::vector<float>> ref_lg(total, std::vector<float>(kV));
    State S{};
    for (uint32_t p = 0; p < total; ++p) {
        before[p] = S;
        serial_step(w, S, seq, p, ref_lg[p].data(), cross_check && (p < 24 || (p >= kSlots && p < kSlots + 8)));
        if (p + 1 >= prompt) seq[p + 1] = argmax(ref_lg[p].data());
    }
    before[total] = S;
    // Tree decode from the prompt, cycling the forced outcomes.
    State T = before[prompt - 1];
    std::array<Scratch, kL> X{};
    const auto table = commit_table(T, X);
    uint32_t pos0 = prompt - 1, step = 0;
    const uint32_t n_out = shape == tr::Shape::Top2M6 ? 6u : 5u;
    const Outcome order6[] = {RootOnly, A1, A2, A3, B1, B2};
    const Outcome order5[] = {RootOnly, A1, A2, B1, B2};
    while (pos0 + 6 < total) {
        const Outcome o = shape == tr::Shape::Top2M6 ? order6[step % n_out] : order5[step % n_out];
        const tr::Tree tree = forced_tree(shape, o, seq[pos0], &seq[pos0]);
        CHECK(tree.M == n_out);
        std::vector<float> lg;
        tree_pass(w, T, X, seq, pos0, tree, tree.anc, lg);
        std::vector<int32_t> pred(tree.M);
        for (uint32_t m = 0; m < tree.M; ++m) pred[m] = argmax(lg.data() + m * kV);
        const auto acc = tr::accept(tree, pred.data());
        CHECK(acc.accepted == expected_accept(shape, o));
        // Emitted = accepted drafts + bonus; each must be the serial greedy token, and each accepted row's
        // logits must be the serial M=1 logits at that position, bit for bit.
        for (uint32_t e = 0; e <= acc.accepted; ++e) {
            const uint32_t row = acc.rows[e];
            CHECK(tree.depth[row] == e);
            if (e) CHECK(tree.token[row] == seq[pos0 + e]);
            CHECK(std::memcmp(lg.data() + row * kV, ref_lg[pos0 + e].data(), kV * sizeof(float)) == 0);
            ++st.compared_rows;
        }
        CHECK(acc.bonus == seq[pos0 + acc.accepted + 1]);
        // Commit the winning path; the live state must equal the serial state after the same tokens.
        tr::commit_cpu(table.data(), uint32_t(table.size()), pos0, acc);
        pos0 += acc.accepted + 1;
        CHECK(T == before[pos0]);
        ++st.state_checks;
        ++st.outcome[o];
        ++st.steps;
        st.emitted += acc.accepted + 1;
        ++step;
    }
}

// Negative control: present siblings as one chain (wrong ancestor masks). Must break parity at depth >= 1.
void negative_control(const Weights& w) {
    const uint32_t prompt = 9, total = 20;
    std::vector<int32_t> seq(total + 8);
    for (uint32_t p = 0; p < prompt; ++p) seq[p] = int32_t((p * 17u + 5u) % kV);
    std::vector<State> before(total + 1);
    std::vector<std::vector<float>> ref_lg(total, std::vector<float>(kV));
    State S{};
    for (uint32_t p = 0; p < total; ++p) {
        before[p] = S;
        serial_step(w, S, seq, p, ref_lg[p].data(), false);
        if (p + 1 >= prompt) seq[p + 1] = argmax(ref_lg[p].data());
    }
    const uint32_t pos0 = prompt - 1;
    const tr::Tree tree = forced_tree(tr::Shape::Top2M6, B2, seq[pos0], &seq[pos0]);
    State T = before[pos0];
    std::array<Scratch, kL> X{};
    std::vector<float> good, bad;
    tree_pass(w, T, X, seq, pos0, tree, tree.anc, good);
    T = before[pos0];
    // Keep depths equal to the tree's so only the visibility changes: row 4 (b2) depth 2 -> mask {0,2,4}
    // in the tree; corrupt it to {0,1,4} (a1 instead of b1 as its parent).
    uint64_t corrupt = tree.anc & ~(0xffull << 32);
    corrupt |= uint64_t(0x13) << 32;
    tree_pass(w, T, X, seq, pos0, tree, corrupt, bad);
    CHECK(std::memcmp(good.data(), bad.data(), 4 * kV * sizeof(float)) == 0);           // rows 0..3 untouched
    CHECK(std::memcmp(good.data() + 4 * kV, bad.data() + 4 * kV, kV * sizeof(float)) != 0);  // b2 diverges
    CHECK(std::memcmp(good.data() + 4 * kV, ref_lg[pos0 + 2].data(), kV * sizeof(float)) == 0);
    std::printf("negative control: corrupted ancestor mask of b2 changes its logits; correct mask matches serial\n");

    // Surgical M3: both siblings occupy the same logical position. Check
    // both wins and neither; committing the losing row must break parity.
    for (unsigned winner : {0u, 1u, 2u}) {
        const int32_t next = seq[pos0 + 1];
        const auto rescue = tr::make_root_rescue(seq[pos0], {winner == 1 ? next : (next + 1) % int(kV)},
                                                 winner == 2 ? next : (next + 2) % int(kV), .5f, 2);
        CHECK(rescue.M == 3);
        T = before[pos0];
        tree_pass(w, T, X, seq, pos0, rescue, rescue.anc, good);
        int32_t pred[3];
        for (unsigned m = 0; m < 3; ++m) pred[m] = argmax(good.data() + m * kV);
        auto win = tr::accept(rescue, pred);
        CHECK(win.accepted == unsigned(winner != 0) && win.rows[win.accepted] == winner);
        CHECK(win.bonus == seq[pos0 + 1 + win.accepted]);
        CHECK(!std::memcmp(good.data() + winner * kV, ref_lg[pos0 + win.accepted].data(), kV * sizeof(float)));
        const auto entries = commit_table(T, X);
        tr::commit_cpu(entries.data(), uint32_t(entries.size()), pos0, win);
        CHECK(T == before[pos0 + 1 + win.accepted]);
        if (winner) {
            win.path = 3 - winner;
            tr::commit_cpu(entries.data(), uint32_t(entries.size()), pos0, win);
            CHECK(!(T == before[pos0 + 2]));
        }
    }
    std::puts("M3: root/top1/runner logits and state match serial; losing commits rejected");

    // Exercise a deep rescue through physical row 11, including multiple pool wraps.
    tr::Tree wide = tree;
    wide.M = 12;
    for (uint32_t m = 6; m < wide.M; ++m) {
        wide.parent[m] = m == 6 ? 4 : int8_t(m - 1);
        wide.token[m] = seq[pos0 + m - 3];
    }
    CHECK(tr::finalize(wide));
    T = before[pos0];
    tree_pass(w, T, X, seq, pos0, wide, wide.anc, good);
    int32_t preds[12];
    for (uint32_t m = 0; m < wide.M; ++m) preds[m] = argmax(good.data() + m * kV);
    const auto acc = tr::accept(wide, preds);
    CHECK(acc.accepted == 8 && acc.rows[8] == 11 && acc.bonus == seq[pos0 + 9]);
    for (uint32_t e = 0; e <= acc.accepted; ++e)
        CHECK(!std::memcmp(good.data() + acc.rows[e] * kV, ref_lg[pos0 + e].data(), kV * sizeof(float)));
    const auto table = commit_table(T, X);
    tr::commit_cpu(table.data(), uint32_t(table.size()), pos0, acc);
    CHECK(T == before[pos0 + 9]);
    std::printf("M12: depth-8 rescue logits and committed state bit-exact vs serial\n");
}
}  // namespace

int main() {
    const Weights w(0x5eedull);
    // Unit checks of the topology ABI.
    {
        const auto t6 = tr::make_top2(tr::Shape::Top2M6, 1, {2, 3, 4}, 5, 6);
        CHECK(t6.M == 6 && t6.anc == 0x2b'15'0b'05'03'01ull);
        const uint8_t masks[6] = {0x01, 0x03, 0x05, 0x0b, 0x15, 0x2b};
        const uint8_t depth[6] = {0, 1, 1, 2, 2, 3};
        for (uint32_t m = 0; m < 6; ++m) {
            CHECK(t6.mask[m] == masks[m] && t6.depth[m] == depth[m]);
            CHECK(vjds41tree::mask(t6.anc, m) == masks[m] && vjds41tree::depth(t6.anc, m) == depth[m]);
        }
        CHECK(vjds41tree::at_depth(t6.anc, 5, 0) == 0 && vjds41tree::at_depth(t6.anc, 5, 1) == 1 &&
              vjds41tree::at_depth(t6.anc, 5, 2) == 3 && vjds41tree::at_depth(t6.anc, 5, 3) == 5);
        CHECK(vjds41tree::at_depth(t6.anc, 4, 1) == 2 && vjds41tree::at_depth(t6.anc, 4, 2) == 4);
        CHECK(tr::make_top2(tr::Shape::Top2M6, 1, {2, 3, 4}, 2, 6).M == 0);  // duplicate sibling rejected
        CHECK(tr::tree_verify_requested("1") && !tr::tree_verify_requested("0") && !tr::tree_verify_requested(nullptr) &&
              !tr::tree_verify_requested("on"));
        tr::Gate g{{4, 128}, false};
        CHECK(tr::step_eligible(t6, 10, g));
        CHECK(!tr::step_eligible(t6, 125, g));   // HCA ratio-128 group completes at depth 2 -> linear fallback
        CHECK(!tr::step_eligible(t6, 600, g));   // long context needs the select twin
        g.have_select_twin = true;
        CHECK(tr::step_eligible(t6, 600, g));
    }
    negative_control(w);
    Stats st;
    // Short context (pos < 128, active_lo > 0) and window wrap (pos >= 128, Split-KV wph=2), both shapes,
    // prompts chosen so the forced outcomes land on every pos0 mod 4 (CSA group completion at every depth).
    for (const auto shape : {tr::Shape::Top2M6, tr::Shape::Top2M5}) {
        const bool xc = shape == tr::Shape::Top2M6;
        for (const uint32_t prompt : {1u, 2u, 3u, 4u}) run(w, shape, prompt, 30, st, xc && prompt == 1u);
        run(w, shape, 118, 156, st, xc);
    }
    std::printf("linear Split-KV kernel (M=1) == scalar reference on %u layer-rows\n", g_linear_checks);
    std::printf("tree-vs-serial parity: %u steps, %u emitted tokens, %u logit rows bit-exact, %u live-state checks\n",
                st.steps, st.emitted, st.compared_rows, st.state_checks);
    for (uint32_t o = 0; o < kOutcomes; ++o) {
        std::printf("  %-18s %3u steps\n", kName[o], st.outcome[o]);
        CHECK(st.outcome[o] > 0);
    }
    std::printf("PASS\n");
    return 0;
}
