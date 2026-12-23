// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_MEGA_FUSE (fused verify wo_a + wo_b activation quant), offline:
//   1. ABI / env selection / default-off / virtual slot map (every v3 row exactly once, inside its WG).
//   2. Data-path parity on the live DS41 shape (fused WoA replayed with the LDS-staged slot algorithm,
//      the reference with the plain v3 baseline row body) (dg = 4096, rows = 1024, groups = 2/3 per TP=3 rank),
//      M = 2..6, W4A4 / Q8 / W4A8 quant codecs: the two-kernel reference (v3 standalone grid writes FP32
//      o_a, then dense_v5_quant's standalone grid quantises it into the verify scratch) versus the fused
//      dispatch driven by the HOST PASS'S OWN packets (WGs replayed in a shuffled order, each WG = its 16
//      v3 slots then its wave-0 octet quant). FP32 image, q bytes and scale bytes are compared bit-for-bit,
//      the consumer's re-pointed x/xs read exactly the reference bytes, and the wo_a input is untouched.
//   3. Negative controls: a one-bit fault is caught; WITHOUT the relocation the fused order corrupts the
//      wo_a input (the race the relocation exists for).
//   4. Host fusion pass: rewrite, consumer x/xs re-point (dense @0 and wob_ar_v6 @128), patch remap, a
//      40-layer launch count (589 -> 549), idempotence and every decline.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_mega_fuse.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace v3 = vjverify::v3;
namespace mg = vjmega;
namespace d = vjdensev3;
namespace tb = vjds41trunk_b;
using vegajet::vmengine::BatchDispatch;
using Patch = vegajet::vmengine::Ds41VerifyTemplateCache::Patch;
using Bytes = std::vector<uint8_t>;

// ------------------------------------------------------------------ v3 row transliteration (baseline)
int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    uint32_t r = static_cast<uint32_t>(c);
    for (int i = 0; i < 4; ++i) r += static_cast<uint32_t>(int32_t(int8_t(a >> (8 * i))) * int32_t(int8_t(b >> (8 * i))));
    return static_cast<int32_t>(r);
}
uint32_t nib(uint32_t w, int k) { return k == 0 ? (w ^ 0x88888888u) & 0x0F0F0F0Fu : ((w ^ 0x88888888u) >> 4) & 0x0F0F0F0Fu; }
int32_t dot_q4(const uint32_t w[4], const uint32_t xa[4], const uint32_t xb[4]) {
    int32_t r = sdot4(nib(w[0], 0), xa[0], 0);
    r = sdot4(nib(w[0], 1), xa[1], r); r = sdot4(nib(w[1], 0), xa[2], r); r = sdot4(nib(w[1], 1), xa[3], r);
    r = sdot4(nib(w[2], 0), xb[0], r); r = sdot4(nib(w[2], 1), xb[1], r); r = sdot4(nib(w[3], 0), xb[2], r);
    return sdot4(nib(w[3], 1), xb[3], r);
}
float h2f(uint16_t h) {
    const uint32_t e = (h >> 10) & 31u, f = h & 0x3FFu;
    float v = e == 0 ? std::ldexp(float(f), -24) : std::ldexp(float(f | 0x400u), int(e) - 25);
    return (h >> 15) ? -v : v;
}
float tree(const float in[64]) {  // xor 32, then sum32 (16, 8, 4, 2, 1)
    float a[64], b[64];
    std::memcpy(a, in, sizeof a);
    for (uint32_t mask : {32u, 16u, 8u, 4u, 2u, 1u}) {
        for (uint32_t l = 0; l < 64u; ++l) b[l] = a[l] + a[l ^ mask];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}
uint16_t bf16(float z) {
    uint32_t u; std::memcpy(&u, &z, 4);
    u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}
// One v3 row r of `group`: the Wave64 body of compute_woa_impl, all 64 lanes then the reduction tree.
void woa_row(const v3::WoAArgs& a, uint32_t groups, uint32_t group, uint32_t r) {
    const auto& g = a.base;
    const uint32_t nb = g.dg / 32u;
    const auto* W = reinterpret_cast<const uint8_t*>(uintptr_t(g.weights));
    const auto* S = W + uint64_t(groups) * g.rows * (g.dg / 2u);
    const auto* X = reinterpret_cast<const uint8_t*>(uintptr_t(a.scratch)) + uint64_t(group) * g.m * nb * 48u;
    const uint32_t wbase = (group * g.rows + r) * nb;
    float lanes[6][64];
    for (uint32_t lane = 0; lane < 64u; ++lane) {
        float acc[6] = {};
        for (uint32_t b = lane; b < nb; b += 64u) {
            uint32_t wt[4]; uint16_t sh;
            std::memcpy(wt, W + uint64_t(wbase + b) * 16u, 16);
            std::memcpy(&sh, S + uint64_t(wbase + b) * 2u, 2);
            const float sc = h2f(sh);
            for (uint32_t t = 0; t < g.m; ++t) {
                const uint8_t* q = X + uint64_t(t * nb + b) * 48u;
                uint32_t xa[4], xb[4]; float xs; int32_t sum;
                std::memcpy(xa, q, 16); std::memcpy(xb, q + 16, 16); std::memcpy(&xs, q + 32, 4); std::memcpy(&sum, q + 36, 4);
                acc[t] = std::fmaf(float(dot_q4(wt, xa, xb) - sum), sc * xs, acc[t]);
            }
        }
        for (uint32_t t = 0; t < 6u; ++t) lanes[t][lane] = acc[t];
    }
    for (uint32_t t = 0; t < g.m; ++t) {
        const float z = tree(lanes[t]);
        const uint64_t i = uint64_t(t) * g.out_stride + group * g.rows + r;
        if (g.flags & 2u) reinterpret_cast<float*>(uintptr_t(g.out))[i] = z;
        else reinterpret_cast<uint16_t*>(uintptr_t(g.out))[i] = bf16(z);
    }
}
// The fused kernel's woa_lds_slot (= upstream compute_woa_lds on a virtual slot): rows {vbx*8 + vw, +4},
// 2-token x 64-block LDS tiles copied from the scratch, `valid`-gated fmaf per (row, token), then the
// same reduction / store. Replayed independently of woa_row so the parity check compares two algorithms.
constexpr uint32_t kStageTok = 2, kStageBlk = 64;
void woa_slot_lds(const v3::WoAArgs& a, uint32_t groups, uint32_t group, uint32_t vbx, uint32_t vw, float* out) {
    const auto& g = a.base;
    const uint32_t nb = g.dg / 32u, rows = g.rows, last = rows - 1u, row = vbx * 8u + vw;
    const uint32_t r0 = row < rows ? row : last, r1 = row + 4u < rows ? row + 4u : last;
    const auto* W = reinterpret_cast<const uint8_t*>(uintptr_t(g.weights));
    const auto* S = W + uint64_t(groups) * rows * (g.dg / 2u);
    const auto* X = reinterpret_cast<const uint8_t*>(uintptr_t(a.scratch)) + uint64_t(group) * g.m * nb * 48u;
    uint8_t tile[kStageTok][kStageBlk][48];
    std::memset(tile, 0xCD, sizeof tile);  // stale LDS: only (tt < tc, lane < cnt) entries are ever used
    for (uint32_t t0 = 0; t0 < g.m; t0 += kStageTok) {
        const uint32_t tc = std::min(g.m - t0, kStageTok);
        float acc[2][kStageTok][64] = {};
        for (uint32_t b0 = 0; b0 < nb; b0 += kStageBlk) {
            const uint32_t cnt = std::min(nb - b0, kStageBlk);
            for (unsigned tid = 0; tid < mg::kThreads; ++tid) {
                unsigned tok = tid >> 8, j = tid & 255u;
                if (tok < tc && j < cnt * 3u)
                    std::memcpy(&tile[tok][j / 3][16 * (j % 3)], X + ((t0 + tok) * nb + b0) * 48u + j * 16u, 16);
            }
            for (uint32_t lane = 0; lane < 64u; ++lane) {
                const bool valid = lane < cnt;
                const uint32_t b = valid ? b0 + lane : nb - 1u;
                for (uint32_t rr = 0; rr < 2u; ++rr) {
                    const uint32_t wb = (group * rows + (rr ? r1 : r0)) * nb + b;
                    uint32_t wt[4]; uint16_t sh;
                    std::memcpy(wt, W + uint64_t(wb) * 16u, 16);
                    std::memcpy(&sh, S + uint64_t(wb) * 2u, 2);
                    const float sc = h2f(sh);
                    for (uint32_t tt = 0; tt < kStageTok; ++tt) {
                        const uint8_t* q = tile[tt][valid ? lane : 0u];
                        uint32_t xa[4], xb[4]; float xs; int32_t sum;
                        std::memcpy(xa, q, 16); std::memcpy(xb, q + 16, 16); std::memcpy(&xs, q + 32, 4); std::memcpy(&sum, q + 36, 4);
                        const float n = std::fmaf(float(dot_q4(wt, xa, xb) - sum), sc * xs, acc[rr][tt][lane]);
                        if (valid) acc[rr][tt][lane] = n;
                    }
                }
            }
        }
        for (uint32_t tt = 0; tt < tc; ++tt)
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                const uint32_t r = rr ? row + 4u : row;
                const float z = tree(acc[rr][tt]);
                if (r >= rows) continue;
                const uint64_t i = uint64_t(t0 + tt) * g.out_stride + group * rows + r;
                out[(t0 + tt) * mg::kRows + r % mg::kRows] = z;
                if (g.flags & 2u) reinterpret_cast<float*>(uintptr_t(g.out))[i] = z;
                else reinterpret_cast<uint16_t*>(uintptr_t(g.out))[i] = bf16(z);
            }
    }
}
// Standalone v3 grid: (rows/8) x groups WGs, 4 waves, rows {bx*8 + w, +4}.
void woa_v3_grid(const v3::WoAArgs& a, uint32_t groups) {
    for (uint32_t group = 0; group < groups; ++group)
        for (uint32_t bx = 0; bx < (a.base.rows + 7u) / 8u; ++bx)
            for (uint32_t w = 0; w < 4u; ++w)
                for (uint32_t r = bx * 8u + w; r < a.base.rows && r < bx * 8u + w + 8u; r += 4u) woa_row(a, groups, group, r);
}

// ------------------------------------------------------------------ quant (ds_swizzle bitmask semantics)
// swizzle(and=0x1F, xor=m): lane l reads lane (l & ~31) | ((l & 31) ^ m) -- never crosses a 32-lane half.
template <class T> T swz(const T* v, uint32_t l, uint32_t m) { return v[(l & ~31u) | ((l & 31u) ^ m)]; }
// One 32/64-lane group: lane -> (16-byte load address, live, block). Shared octet math of both kernels.
struct LaneJob { uint64_t addr; bool live; uint32_t block, sub; };
template <bool Four> void quant_lanes(const vjsol::Quant& a, const LaneJob* job, uint32_t n) {
    float mx[64]; uint32_t q[64]; uint4 v[64];
    for (uint32_t l = 0; l < n; ++l) {
        v[l] = tb::tb_ld128_cached(tb::tb_make_srd(job[l].addr), 0);
        mx[l] = d::max_abs4(v[l]);
    }
    for (uint32_t m : {4u, 2u, 1u}) {
        float nx[64];
        for (uint32_t l = 0; l < n; ++l) nx[l] = std::fmax(mx[l], swz(mx, l, m));
        std::memcpy(mx, nx, sizeof nx);
    }
    constexpr auto format = Four ? d::kW4A4 : d::kQ8;
    for (uint32_t l = 0; l < n; ++l) q[l] = d::pack_codes<format>(v[l], mx[l]);
    for (uint32_t l = 0; l < n; ++l) {
        const auto& j = job[l];
        if (!j.live) continue;
        auto* Q = reinterpret_cast<uint32_t*>(uintptr_t(a.q));
        if (Four) {
            if (!(j.sub & 1u)) Q[j.block * 4u + j.sub / 2u] = q[l] | (swz(q, l, 1u) << 16);
        } else {
            Q[j.block * 8u + j.sub] = q[l];
        }
        if (!j.sub) {
            const float s = Four ? mx[l] * (1.f / 7.f) : mx[l] / 127.f;
            std::memcpy(reinterpret_cast<uint8_t*>(uintptr_t(a.scale)) + uint64_t(j.block * (Four ? 2u : 1u)) * 4u, &s, 4);
        }
    }
}
// vj_verify_dense_v5_quant standalone grid: (cols/256) x M WGs, 32 lanes, i in {0, 4}.
void ref_quant_grid(const vjsol::Quant& a) {
    for (uint32_t m = 0; m < a.M; ++m)
        for (uint32_t bx = 0; bx < a.cols / vjsol::quant_cols; ++bx)
            for (uint32_t i = 0; i < 8u; i += 4u) {
                LaneJob job[32];
                for (uint32_t tid = 0; tid < 32u; ++tid) {
                    const uint32_t sub = tid % 8u, b = bx * 8u + tid / 8u;
                    job[tid] = {a.src + uint64_t(m) * a.stride + (b + i) * 128u + sub * 16u, true, m * (a.cols / 32u) + b + i, sub};
                }
                if (a.format == d::kW4A4) quant_lanes<true>(a, job, 32); else quant_lanes<false>(a, job, 32);
            }
}
// Fused WG (bx, group): 8 waves x 2 virtual v3 slots, barrier, wave-0 octet quant of its own block.
void fused_wg(const mg::Args& f, uint32_t groups, uint32_t bx, uint32_t group, std::vector<uint8_t>* owner) {
    alignas(16) float out[6 * mg::kRows]{};
    for (uint32_t w = 0; w < mg::kWaves; ++w)
        for (uint32_t j = 0; j < mg::kSlots; ++j) {
            const auto s = mg::slot(bx, w, j);
            for (uint32_t r = s.vbx * 8u + s.vwave; r < f.woa.base.rows && r < s.vbx * 8u + s.vwave + 8u; r += 4u) {
                VJ_CHECK(r >= bx * mg::kRows && r < (bx + 1u) * mg::kRows);  // a WG only writes its own 32 rows
                if (owner) ++(*owner)[group * f.woa.base.rows + r];
            }
            woa_slot_lds(f.woa, groups, group, s.vbx, s.vwave, out);
        }
    const uint32_t b = (group * f.woa.base.rows + bx * mg::kRows) / 32u;
    LaneJob job[64];
    for (uint32_t lane = 0; lane < 64u; ++lane) {
        const uint32_t m = lane / 8u, sub = lane % 8u;
        const bool live = m < f.q.M;
        job[lane] = {uintptr_t(out) + (live ? m : 0u) * 128u + sub * 16u, live, m * (f.q.cols / 32u) + b, sub};
    }
    if (mg::four(f.q)) quant_lanes<true>(f.q, job, 64); else quant_lanes<false>(f.q, job, 64);
}

// ------------------------------------------------------------------ packets
constexpr uint64_t kWoa = 0x1000, kQuant = 0x2000, kFused = 0x3000, kOther = 0x9000;
constexpr uint64_t kDense[2][3] = {{0x4000, 0x4001, 0x4002}, {0x4100, 0x4101, 0x4102}};
constexpr uint64_t kWobar[2] = {0x5000, 0x5001};
std::map<std::string, uint64_t> kernel_map(bool fused = true) {
    std::map<std::string, uint64_t> km{{v3::kWoASymbol, kWoa}, {vjsol::prep, kQuant}};
    if (fused) km[mg::kSymbol] = km[mg::kM1Symbol] = kFused;
    for (uint32_t f = 0; f < 3; ++f) km[vjsol::dense_m1[f]] = kDense[0][f];
    km[vjwar6::kM1Symbol] = kWobar[0];
    for (uint32_t w = 0; w < 2; ++w)
        for (uint32_t f = 0; f < 3; ++f) km[vjsol::dense[w][f]] = kDense[w][f];
    km[vjwar6::kSymbols[0]] = kWobar[0];
    km[vjwar6::kSymbols[1]] = kWobar[1];
    return km;
}
template <class T> BatchDispatch packet(uint64_t ko, uint32_t wg, uint32_t gx, uint32_t gy, const T& a) {
    BatchDispatch p;
    p.kernel_object = ko; p.wg_x = wg; p.grid_x = gx * wg; p.grid_y = gy; p.barrier = true;
    std::memcpy(p.kernarg, &a, sizeof a);
    p.kernarg_bytes = sizeof a;
    return p;
}
BatchDispatch other(uint32_t tag) {
    BatchDispatch p;
    p.kernel_object = kOther + tag; p.grid_x = 256; p.kernarg_bytes = 8;
    return p;
}
bool is_coprune(const Patch& p) { return p.kind == Patch::Coprune; }
bool same(const BatchDispatch& x, const BatchDispatch& y) {
    return x.kernel_object == y.kernel_object && x.grid_x == y.grid_x && x.grid_y == y.grid_y && x.wg_x == y.wg_x &&
           x.kernarg_bytes == y.kernarg_bytes && !std::memcmp(x.kernarg, y.kernarg, sizeof x.kernarg) &&
           x.barrier == y.barrier && x.system_collective == y.system_collective && x.bar0_collective == y.bar0_collective;
}

// One rank's live-shaped wo_a -> quant -> wo_b triple over real host buffers.
struct Layer {
    uint32_t M, groups, F;
    Bytes weights, xq, scratch;      // scratch: wo_a Q8 input at its base (live layout)
    std::vector<float> out, y;
    uint64_t scratch_va = 0, scratch_bytes = 0;
    v3::WoAArgs woa{};
    vjsol::Quant q{};
    vjsol::DualArgs c{};             // consumer after vjsol::prepare (x/xs = q/scale)
};
std::mt19937 rng(8888);
void build(Layer& L, uint32_t M, uint32_t groups, uint32_t F, uint32_t rows = 1024, uint32_t dg = 4096, bool f32 = true) {
    L.M = M; L.groups = groups; L.F = F;
    const uint32_t nb = dg / 32u, out_stride = groups * rows + 96u;
    L.weights.resize(uint64_t(groups) * rows * (dg / 2u) + uint64_t(groups) * rows * nb * 2u);
    for (auto& b : L.weights) b = uint8_t(rng());
    auto* sc = reinterpret_cast<uint16_t*>(L.weights.data() + uint64_t(groups) * rows * (dg / 2u));
    for (uint64_t i = 0; i < uint64_t(groups) * rows * nb; ++i) sc[i] = uint16_t(0x1c00 + rng() % 0x1400) | uint16_t((rng() & 1u) << 15);
    // Verify scratch: wo_a Q8 blocks [group][M][nb] at the base, then room for the relocated quant output.
    const uint64_t xbytes = uint64_t(groups) * M * nb * 48u;
    L.scratch_bytes = std::max<uint64_t>(xbytes, vjsol::quant_bytes) + vjsol::quant_bytes + 256u;
    L.scratch.assign(L.scratch_bytes + 256u, 0xA5);
    L.scratch_va = (uintptr_t(L.scratch.data()) + 255u) & ~uint64_t(255u);
    for (uint64_t blk = 0; blk < uint64_t(groups) * M * nb; ++blk) {
        uint8_t* p = reinterpret_cast<uint8_t*>(uintptr_t(L.scratch_va)) + blk * 48u;
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) { const int8_t c = int8_t(int(rng() % 255) - 127); p[i] = uint8_t(c); sum += c; }
        const float s = float(rng() % 1000 + 1) * 1e-4f;
        sum *= 8;
        std::memcpy(p + 32, &s, 4); std::memcpy(p + 36, &sum, 4); std::memset(p + 40, 0, 8);
    }
    L.out.assign(uint64_t(M) * out_stride, -7.f);
    L.y.assign(uint64_t(M) * 5120u, 0.f);
    L.woa.base = {0x10, uintptr_t(L.weights.data()), uintptr_t(L.out.data()), M, rows, dg, groups * dg, out_stride, f32 ? 2u : 0u};
    L.woa.scratch = L.scratch_va;
    // The wo_b dense as ds41_dense_trunk_steps builds it, then push_sol's vjsol::prepare.
    d::DualArgs a{};
    a.w_a = 0x7000000; a.ws_a = 0x7800000; a.x = uintptr_t(L.out.data()); a.y_a = uintptr_t(L.y.data());
    a.rows_a = 5120; a.cols = groups * rows; a.format = F; a.flags = 1; a.M = M;
    a.x_tok_bytes = out_stride * 4u; a.y_a_tok_bytes = 5120u * 4u;
    L.q = vjsol::prepare(a, L.scratch_va);
    L.c = a;
}
std::vector<BatchDispatch> triple(const Layer& L) {
    return {packet(kWoa, 256, (L.woa.base.rows + 7u) / 8u, L.groups, L.woa),
            packet(kQuant, vjsol::quant_threads, L.q.cols / vjsol::quant_cols, L.M, L.q),
            packet(kDense[L.M > 4u][L.F], vjsol::threads, vjsol::grid(L.c), 1, L.c)};
}
mg::Kernels kernels_for(const Layer& L, bool fused = true) {
    return mg::kernels(kernel_map(fused), L.M, L.scratch_va, L.scratch_bytes);
}

uint64_t woa_x_bytes_check(const Layer& L) { return mg::woa_x_bytes(L.woa, L.groups); }

// ------------------------------------------------------------------ 1. ABI / selection / slot map
void abi_and_selection() {
    VJ_CHECK(sizeof(mg::Args) == 96 && offsetof(mg::Args, q) == 56 && mg::kThreads == 512 && mg::kRows == 32);
    VJ_CHECK(!std::strcmp(mg::kSymbol, "vj_woa_w4_verify_v3_q") && !std::strcmp(mg::kObject, "vj_ds41_verify_woa_quant.hsaco"));
    unsetenv("VJ_DS41_VERIFY_MEGA_FUSE");
    VJ_CHECK(!mg::env_on());
    for (const char* v : {"0", "on", "true", "", "11"}) { setenv("VJ_DS41_VERIFY_MEGA_FUSE", v, 1); VJ_CHECK(!mg::env_on()); }
    setenv("VJ_DS41_VERIFY_MEGA_FUSE", "1", 1);
    VJ_CHECK(mg::env_on());
    unsetenv("VJ_DS41_VERIFY_MEGA_FUSE");
    // Slot map: per WG the 8 waves x 2 slots cover v3 rows bx*32 .. +31 exactly once.
    for (uint32_t bx = 0; bx < 4; ++bx) {
        uint32_t hit[32] = {};
        for (uint32_t w = 0; w < 8; ++w)
            for (uint32_t j = 0; j < 2; ++j) {
                const auto s = mg::slot(bx, w, j);
                for (uint32_t r = s.vbx * 8 + s.vwave; r < s.vbx * 8 + s.vwave + 8; r += 4) {
                    VJ_CHECK(r >= bx * 32 && r < bx * 32 + 32);
                    ++hit[r - bx * 32];
                }
            }
        for (uint32_t h : hit) VJ_CHECK(h == 1);
    }
    VJ_CHECK(!mg::kernels(kernel_map(), 7, 1, 1).any() && mg::kernels(kernel_map(), 1, 1, 1).any() &&
             !mg::kernels(kernel_map(false), 4, 1, 1).any() && mg::kernels(kernel_map(), 4, 1, 1).any());
}

// ------------------------------------------------------------------ 2./3. data-path parity
struct Counts { uint32_t configs = 0; uint64_t bytes = 0; };
void parity(uint32_t M, uint32_t groups, Counts& cnt) {
    // Reference wo_a image once per (M, groups); quant codecs replay on copies.
    Layer base;
    build(base, M, groups, d::kW4A4);
    const Bytes scratch0 = base.scratch;
    woa_v3_grid(base.woa, groups);
    const std::vector<float> ref_out = base.out;
    for (uint32_t F : {d::kW4A4, d::kQ8, d::kW4A8}) {
        Layer L;
        build(L, M, groups, F);
        // Same weights / input as `base` (the codec only changes the quant): copy them over.
        L.weights = base.weights; L.woa.base.weights = uintptr_t(L.weights.data());
        std::memcpy(reinterpret_cast<void*>(uintptr_t(L.scratch_va)), reinterpret_cast<const void*>(uintptr_t(base.scratch_va)),
                    woa_x_bytes_check(L));
        const Bytes in0(reinterpret_cast<uint8_t*>(uintptr_t(L.scratch_va)),
                        reinterpret_cast<uint8_t*>(uintptr_t(L.scratch_va)) + L.scratch_bytes);
        // ---- reference: v3 grid (already = ref_out) then the standalone quant into scratch base.
        std::copy(ref_out.begin(), ref_out.end(), L.out.begin());
        ref_quant_grid(L.q);
        const Bytes ref_q(reinterpret_cast<uint8_t*>(uintptr_t(L.q.q)), reinterpret_cast<uint8_t*>(uintptr_t(L.q.q)) + mg::q_bytes(L.q));
        const Bytes ref_s(reinterpret_cast<uint8_t*>(uintptr_t(L.q.scale)),
                          reinterpret_cast<uint8_t*>(uintptr_t(L.q.scale)) + mg::scale_bytes(L.q));
        // Reference also covers its own definition: dense_v5 CPU quant (max over 8 octets, pack_codes).
        // ---- fused: restore the pre-step memory image, run the host pass, replay its packets.
        std::memcpy(reinterpret_cast<void*>(uintptr_t(L.scratch_va)), in0.data(), in0.size());
        std::fill(L.out.begin(), L.out.end(), -7.f);
        auto ds = triple(L);
        ds.insert(ds.begin(), other(1));
        ds.push_back(other(2));
        std::vector<Patch> ps;
        Patch pb{Patch::Bar0, 3, 0};  // a patch on the consumer that does not touch x/xs
        pb.offset = offsetof(d::DualArgs, M);
        ps.push_back(pb);
        VJ_CHECK(mg::fuse_run(ds, 0, &ps, kernels_for(L), M, is_coprune) == 1 && ds.size() == 4);
        VJ_CHECK(ps[0].packet == 2);
        mg::Args f;
        std::memcpy(&f, ds[1].kernarg, sizeof f);
        VJ_CHECK(ds[1].kernel_object == kFused && ds[1].wg_x == 512 && ds[1].grid_x == 32 * 512 && ds[1].grid_y == groups &&
                 ds[1].kernarg_bytes == 96 && mg::supported(f, ds[1].grid_y));
        VJ_CHECK(!std::memcmp(&f.woa, &L.woa, sizeof f.woa));
        d::DualArgs c;
        std::memcpy(&c, ds[2].kernarg, sizeof c);
        VJ_CHECK(c.x == f.q.q && c.xs == f.q.scale && c.x != L.q.q);
        std::vector<uint32_t> order(32u * groups);
        std::iota(order.begin(), order.end(), 0u);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<uint8_t> owner(groups * 1024u, 0);
        for (uint32_t o : order) fused_wg(f, ds[1].grid_y, o % 32u, o / 32u, &owner);
        for (uint8_t h : owner) VJ_CHECK(h == 1);
        // FP32 image, q / scale bytes as the consumer reads them, untouched wo_a input.
        VJ_CHECK(!std::memcmp(L.out.data(), ref_out.data(), ref_out.size() * 4));
        VJ_CHECK(!std::memcmp(reinterpret_cast<void*>(uintptr_t(c.x)), ref_q.data(), ref_q.size()));
        // Scale words the consumer reads: every word for Q8/W4A8; for W4A4 the first float of each 8-byte
        // slot (vjsol::stage reads xs + tok * xs_tok_bytes + b * 8). The W4A4 odd words are written by
        // neither kernel (standalone stores block * 2 only) and read by no consumer: they keep the
        // destination's prior contents in both paths, so they are excluded from the comparison.
        {
            const auto* got = reinterpret_cast<const uint32_t*>(uintptr_t(c.xs));
            const auto* want = reinterpret_cast<const uint32_t*>(ref_s.data());
            const uint32_t words = uint32_t(ref_s.size() / 4u), step = mg::four(L.q) ? 2u : 1u;
            for (uint32_t i = 0; i < words; i += step) VJ_CHECK(got[i] == want[i]);
            if (step == 2u)
                for (uint32_t i = 1; i < words; i += 2u) VJ_CHECK(got[i] == 0xA5A5A5A5u);  // untouched in fused
        }
        VJ_CHECK(!std::memcmp(reinterpret_cast<void*>(uintptr_t(L.scratch_va)), in0.data(), woa_x_bytes_check(L)));
        // Negative control: a one-bit fault in the fused q image must be visible.
        reinterpret_cast<uint8_t*>(uintptr_t(c.x))[ref_q.size() / 2] ^= 1;
        VJ_CHECK(std::memcmp(reinterpret_cast<void*>(uintptr_t(c.x)), ref_q.data(), ref_q.size()) != 0);
        // Negative control: the un-relocated fused order (q at the scratch base) clobbers wo_a input
        // that later WGs still read -> the FP32 image and/or the codes diverge from the reference.
        std::memcpy(reinterpret_cast<void*>(uintptr_t(L.scratch_va)), in0.data(), in0.size());
        mg::Args bad = f;
        bad.q.q = L.q.q; bad.q.scale = L.q.scale;
        for (uint32_t o = 0; o < 32u * groups; ++o) fused_wg(bad, groups, o % 32u, o / 32u, nullptr);
        const bool corrupt = std::memcmp(L.out.data(), ref_out.data(), ref_out.size() * 4) != 0;
        VJ_CHECK(corrupt);
        cnt.bytes += ref_q.size() + ref_s.size() + ref_out.size() * 4;
        ++cnt.configs;
    }
}

// ------------------------------------------------------------------ 4. host pass
void host_pass() {
    // 40-layer launch-count model: the live M=4 stream (589 packets) has 40 wo_a/quant/wo_b triples.
    for (uint32_t M = 1; M <= 6; ++M) {
        Layer L;
        build(L, M, 3, d::kW4A4, 256, 4096);
        std::vector<BatchDispatch> ds;
        for (uint32_t i = 0; i < 589u - 40u * 3u; ++i) ds.push_back(other(i % 7));
        std::vector<BatchDispatch> run;
        for (uint32_t layer = 0, pos = 0; layer < 40u; ++layer) {
            for (uint32_t i = 0; i < 11u && pos < ds.size(); ++i) run.push_back(ds[pos++]);
            for (const auto& p : triple(L)) run.push_back(p);
            if (layer == 39u) while (pos < ds.size()) run.push_back(ds[pos++]);
        }
        VJ_CHECK(run.size() == 589u);
        std::vector<Patch> ps;
        VJ_CHECK(mg::fuse_run(run, 0, &ps, kernels_for(L), M, is_coprune) == 40u && run.size() == 549u);
        VJ_CHECK(mg::fuse_run(run, 0, &ps, kernels_for(L), M, is_coprune) == 0u);  // idempotent
        // wob_ar_v6 consumer (DualArgs @ sizeof(ArArgs)) is re-pointed the same way.
        vjwar6::Args wa{};
        wa.d = L.c;
        auto t = triple(L);
        t[2] = packet(kWobar[M > 4u], 1024, 40, 1, wa);
        std::vector<Patch> pe{Patch{Patch::Bar0, 2, offsetof(vjds41split::ArArgs, epoch)}};
        VJ_CHECK(mg::fuse_run(t, 0, &pe, kernels_for(L), M, is_coprune) == 1 && t.size() == 2 && pe[0].packet == 1);
        vjwar6::Args wb;
        std::memcpy(&wb, t[1].kernarg, sizeof wb);
        mg::Args f;
        std::memcpy(&f, t[0].kernarg, sizeof f);
        VJ_CHECK(wb.d.x == f.q.q && wb.d.xs == f.q.scale && !std::memcmp(&wb.ar, &wa.ar, sizeof wa.ar));
    }
    // ---- declines: each leaves the run byte-identical.
    Layer L;
    build(L, 6, 3, d::kW4A4, 256, 4096);
    const auto k = kernels_for(L);
    auto declines = [&](std::vector<BatchDispatch> ds, std::vector<Patch> ps, const mg::Kernels& kk, uint32_t m) {
        const auto before = ds;
        const auto pb = ps;
        bool ok = mg::fuse_run(ds, 0, &ps, kk, m, is_coprune) == 0 && ds.size() == before.size();
        for (size_t i = 0; ok && i < ds.size(); ++i) ok = same(ds[i], before[i]);
        for (size_t i = 0; ok && i < ps.size(); ++i) ok = ps[i].packet == pb[i].packet;
        return ok;
    };
    VJ_CHECK(!declines(triple(L), {}, k, 6));                                     // control: fuses
    VJ_CHECK(declines(triple(L), {Patch{Patch::Position, 0, 0}}, k, 6));           // patched wo_a
    VJ_CHECK(declines(triple(L), {Patch{Patch::Position, 1, 0}}, k, 6));           // patched quant
    VJ_CHECK(declines(triple(L), {Patch{Patch::Position, 2, offsetof(d::DualArgs, xs)}}, k, 6));  // consumer x/xs patch
    VJ_CHECK(declines(triple(L), {Patch{Patch::Position, 2, offsetof(d::DualArgs, x) - 4}}, k, 6));
    { Patch p{Patch::Coprune, 0, 0}; p.down_packet = 2; VJ_CHECK(declines(triple(L), {p}, k, 6)); }
    VJ_CHECK(declines(triple(L), {}, mg::Kernels{}, 6));                           // flag off
    VJ_CHECK(declines(triple(L), {}, kernels_for(L, false), 6));                   // symbol missing
    VJ_CHECK(declines(triple(L), {}, k, 5) && declines(triple(L), {}, k, 7));      // M mismatch / M = 7
    {   auto kk = k; kk.scratch_bytes = mg::woa_x_bytes(L.woa, 3) + 64; VJ_CHECK(declines(triple(L), {}, kk, 6)); }
    {   auto kk = k; kk.scratch = L.scratch_va + 64; VJ_CHECK(declines(triple(L), {}, kk, 6)); }
    auto mut = [&](auto fn) { Layer l; build(l, 6, 3, d::kW4A4, 256, 4096); fn(l); return declines(triple(l), {}, kernels_for(l), 6); };
    VJ_CHECK(mut([](Layer& l) { l.woa.base.flags = 0; }));                         // BF16 wo_a out
    VJ_CHECK(mut([](Layer& l) { l.woa.base.rows = 72; }));                          // rows % 32 != 0
    VJ_CHECK(mut([](Layer& l) { l.q.src += 4; }));                                  // quant not fed by wo_a
    VJ_CHECK(mut([](Layer& l) { l.q.stride += 4; }));
    VJ_CHECK(mut([](Layer& l) { l.q.cols -= 256; l.c.cols -= 256; }));              // partial column cover
    VJ_CHECK(mut([](Layer& l) { l.c.xs += 4; }));                                   // consumer reads elsewhere
    VJ_CHECK(mut([](Layer& l) { l.c.flags = 1; }));
    VJ_CHECK(mut([](Layer& l) { l.c.y_a = l.woa.scratch + mg::woa_x_bytes(l.woa, 3) + 512; }));  // consumer writes q'
    VJ_CHECK(mut([](Layer& l) { l.woa.base.out = l.woa.base.weights + 64; l.q.src = l.woa.base.out; }));  // out aliases weights
    {   auto t = triple(L); t[2].kernel_object = kOther; VJ_CHECK(declines(t, {}, k, 6)); }      // unknown consumer
    {   auto t = triple(L); t[1].grid_y = 5; VJ_CHECK(declines(t, {}, k, 6)); }
    {   auto t = triple(L); t[0].grid_x += 256; VJ_CHECK(declines(t, {}, k, 6)); }
    {   auto t = triple(L); t[0].system_collective = 1; VJ_CHECK(declines(t, {}, k, 6)); }
    {   auto t = triple(L); t.insert(t.begin() + 1, other(3)); VJ_CHECK(declines(t, {}, k, 6)); }  // not adjacent
    {   auto t = triple(L); t.insert(t.begin() + 2, other(3)); VJ_CHECK(declines(t, {}, k, 6)); }
    {   auto t = triple(L); std::swap(t[0], t[1]); VJ_CHECK(declines(t, {}, k, 6)); }
}
} // namespace

int main() {
    abi_and_selection();
    Counts cnt;
    for (uint32_t M = 1; M <= 6; ++M)
        for (uint32_t groups : {2u, 3u}) parity(M, groups, cnt);
    host_pass();
    std::printf("MEGA_FUSE: %u fused-vs-two-kernel replays (M=1..6, groups 2/3, W4A4/Q8/W4A8, live dg=4096 rows=1024, "
                "shuffled WG order) bit-exact over %llu bytes; race control, host pass (589->549), declines passed\n",
                cnt.configs, static_cast<unsigned long long>(cnt.bytes));
    return 0;
}
