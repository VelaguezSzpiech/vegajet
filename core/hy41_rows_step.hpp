// SPDX-License-Identifier: AGPL-3.0-only
// Verify step: k = 1..kSiteRowsMax rows at positions pos .. pos+k-1 in one pass. Host code only.
// The list of the plain step is built once per row, each on row buffers of its own and on the shared caches, and the rows run launch by launch:
// row 0 of launch i, row 1 of launch i, ... So every row computes exactly what the plain step computes, whatever kernels the arm has.
// Then launches that have a kernel for several rows replace their k copies (rows_merge). Row m of every buffer lies m sizes behind row 0.
#pragma once
#include "core/hy41_arms.hpp"
#include "core/hy41_engram3_rows_step.hpp"
#include "core/hy41_head_step.hpp"
#include "core/hy41_rk.hpp"
#include "core/hy41_rm.hpp"
#include "core/hy41_launch_cache.hpp"
#include "core/hy41_split_step.hpp"
#include "core/hy41_split_rows.hpp"
#include "core/hy41_trips_step.hpp"
#include "core/hy41_gu_s64_step.hpp"
#include "ops/kernels/hy41/vj_hy41_down_rt_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_gu_rows_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_gu_s64_rows_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_rows_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_rows_list_abi.hpp"
#include <cstring>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
namespace vegajet::hy41 {
constexpr uint64_t kSplitRowArea = kSplitAllBytes - kSplitAt;               // both split areas of one row
constexpr uint64_t kRowsInboxBytes = kSplitAt + kSiteRowsMax * kSplitRowArea;

// Allocates buffers of the step for K rows. Caches (what the next step reads) exist once; everything else K times, row m m * size behind row 0.
class RowAlloc {
    Alloc get_;
    uint32_t K_;
    std::map<uint64_t, uint64_t> size_;                                     // row buffers: address of row 0 -> bytes of one row
public:
    RowAlloc(Alloc get, uint32_t K) : get_(std::move(get)), K_(K) {}
    static bool shared(const std::string& n) { return n == "window" || n == "sparse" || n == "raw" || n == "keys" || n == "screen" || n == "far stage" || n == "far packed"; }
    uint64_t operator()(const char* name, uint64_t bytes) {
        if (shared(name)) return get_(name, bytes);
        for (const char* n : {"rn", "z"}) if (!std::strcmp(name, n)) bytes = kMaxValueCols * 4ull;     // inputs of Engram and of dense down: as far apart as those of out, for vj_hy41_rows_q8s*. Not cur: the sites need its rows behind each other
        if (!std::strcmp(name, "sync") && bytes > kSiteSyncBytes) bytes = kSiteSyncBytes;             // fixed distance in the kernels (site_row_args). What @next has behind it would lie in row 1: no @next beside passes over several rows
        if (bytes % 16u) bytes += 16u - bytes % 16u;
        const uint64_t va = get_(name, bytes * K_);
        size_[va] = bytes;
        return va;
    }
    template <class T> T row(const T& zero, uint32_t m) const {             // T: struct of addresses; every word that is a row buffer moves
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % 8 == 0);
        T out = zero;
        for (size_t o = 0; o < sizeof(T); o += 8) {
            uint64_t v; std::memcpy(&v, reinterpret_cast<const uint8_t*>(&zero) + o, 8);
            const auto it = size_.find(v);
            if (it != size_.end()) v += m * it->second, std::memcpy(reinterpret_cast<uint8_t*>(&out) + o, &v, 8);
        }
        return out;
    }
};

// Moves the boxes of an exchange to those of row m (cells: row m of the half; split: area m), or back with back = true.
inline bool rows_shift(Launch& x, uint32_t m, bool back = false) {
    if (!m) return true;
    if (m >= kSiteRowsMax) return false;
    if (far::is_far_kernel(x.kernel)) return true;                          // built with the boxes of its row (core/hy41_far_step.hpp)
    const auto move = [&](uint64_t& v, uint64_t by) { if (v) v = back ? v - m * by : v + m * by; };
    constexpr uint64_t cells = uint64_t(kCells) * sizeof(Cell);
    if (!std::strcmp(x.kernel, "vj_hy41_hc_site") || !std::strcmp(x.kernel, "vj_hy41_site") || !std::strcmp(x.kernel, "vj_hy41_site4_send")) {
        HcSiteKA h; std::memcpy(&h, x.ka, sizeof h);                        // SiteKA starts with it
        for (uint32_t p = 0; p < kCards; ++p) move(h.ex.tx[p], cells), move(h.ex.rx[p], cells);
        std::memcpy(x.ka, &h, sizeof h);
        return true;
    }
    if (!std::strcmp(x.kernel, "vj_hy41_split_first2")) {
        SplitFirstKA f; if (x.bytes != sizeof f) return false;
        std::memcpy(&f, x.ka, sizeof f); for (uint64_t& v : f.tx) move(v, kSplitRowArea); std::memcpy(x.ka, &f, sizeof f);
        return true;
    }
    if (!std::strcmp(x.kernel, "vj_hy41_split_pick2")) {
        SplitPickKA f; if (x.bytes != sizeof f) return false;
        std::memcpy(&f, x.ka, sizeof f); for (uint64_t& v : f.rx) move(v, kSplitRowArea); std::memcpy(x.ka, &f, sizeof f);
        return true;
    }
    // everything else must not exchange with the other cards
    return std::strncmp(x.kernel, "vj_hy41_split", 13) && !is_site4(x.kernel) && !is_site_join(x.kernel) && std::strncmp(x.kernel, "vj_hy41_stripe", 14) &&
           std::strcmp(x.kernel, "vj_hy41_gather") && std::strcmp(x.kernel, "vj_hy41_pick");
}

// The output head's thresholds are written by head_screen8 and read by head_pick, and HeadSide has them once per card: every row needs its own
// (run rows3, 12-25: row 0 was judged by the thresholds of row 1 and lost every score). Returns the number of launches changed: 2, or 0 without the screen.
inline uint32_t rows_own_thresholds(std::vector<Launch>& list, uint64_t thr) {
    uint32_t n = 0;
    for (Launch& x : list) if (!std::strcmp(x.kernel, "vj_hy41_head_screen8") || !std::strcmp(x.kernel, "vj_hy41_head_pick")) {
        HeadArgs a; std::memcpy(&a, x.ka, sizeof a); a.thr = thr; std::memcpy(x.ka, &a, sizeof a); ++n;
    }
    return n;
}

// Launches whose rows read what the row before wrote in the same launch: the index store of a pool reads the raw rows of its earlier positions.
inline bool rows_in_order(const Launch& x) {
    if (!std::strcmp(x.kernel, "vj_hy41_index_store")) return true;
    if (!std::strcmp(x.kernel, "vj_hy41_beside") || !std::strcmp(x.kernel, "vj_hy41_lin_beside")) { BesideKA b; std::memcpy(&b, x.ka, sizeof b); return b.store != 0u; }
    return false;
}

struct RowLaunch { Launch x; bool barrier; uint8_t rows; uint8_t row; uint32_t site; };   // rows: how many this launch computes, from `row` on; site: index in the plain list
// Buffers of the expert kernels for several rows, one set per card, zero before the first pass.
struct RowsExperts { uint64_t list = 0, x = 0, boost = 0, part = 0, done = 0, status = 0, part64 = 0, sync64 = 0; };   // the last two only with gu64
struct RowsOpts { bool lines = true, serial = false, dense = false, experts = false; RowsExperts e; bool attn = false; uint64_t closed = 0; bool split = false; bool share = false; bool few = false; bool onelist = false, duo = false, relay = false, relay_one = false, rmc = false, pair = false; uint32_t walk = 0; bool touch = false, once = false, rmq = false, trips = false, in16 = false; const En2Buffers* engram3 = nullptr; bool kgate = false; bool one_mix = false; };   // trips: values, attention input, close, Engram and argmax with fewer trips to memory one after the other (vj_hy41_rkt.hip).   // rmq: Q/K/norm of the attention with one weight read for all rows (vj_hy41_rmq.hip).   // once: expert gate/up decodes each weight once for all rows, one task a group (vj_hy41_gu_s64_rows_*_o).   // touch: ffn_out keeps its activations in level 2 (vj_hy41_rows_lane8t_k#).   // walk: 0 or the matrix rows of a sending group, 16 or 8: router, down and shared gate/up with one pass over the weights for all rows (vj_hy41_split_first_walk.hip).   // pair: expert down IQ4_XS reads the pieces of a cache line together.   // rmc: attention core with 512 threads and shared keys (vj_hy41_rmc.hip).   // onelist: the choice of 16 makes the list of experts as well.   // share: attention input and gate with one weight read for all rows (rows_share); closed: 64 zero bytes on the card for vj_hy41_rm_core
template <class T> inline bool rows_get(const Launch& x, T& a) { if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a); return true; }
template <class T> inline Launch rows_put(const Launch& like, const char* kernel, const char* what, uint32_t gx, uint32_t block, const T& a) {
    static_assert(sizeof a <= sizeof like.ka);
    Launch x = like;
    x.kernel = kernel, x.what = what, x.gx = gx, x.gy = 1u, x.block = block, x.bytes = sizeof a;
    std::memset(x.ka, 0, sizeof x.ka), std::memcpy(x.ka, &a, sizeof a);
    return x;
}
// Distance between the same address of neighbouring rows, in floats; 0: not evenly apart.
template <class Get> inline uint32_t rows_apart(uint32_t k, Get get) {
    const uint64_t d = get(1u) - get(0u);
    for (uint32_t m = 1; m < k; ++m) if (get(m) - get(m - 1u) != d) return 0u;
    return d % 4u || d > (1u << 24) ? 0u : uint32_t(d / 4u);
}
// k launches of a matrix product with one input vector each -> one launch (lane ffn, the bits of the one-row kernels). False: no such kernel for this launch.
inline bool rows_dense(const std::vector<const std::vector<Launch>*>& l, size_t i, Launch& out) {
    static const char* const q8s8[] = {"", "", "vj_hy41_rows_q8s8_k2", "vj_hy41_rows_q8s8_k3", "vj_hy41_rows_q8s8_k4"};
    static const char* const q8s16[] = {"", "", "vj_hy41_rows_q8s16_k2", "vj_hy41_rows_q8s16_k3", "vj_hy41_rows_q8s16_k4"};
    static const char* const lane8[] = {"", "", "vj_hy41_rows_lane8_k2", "vj_hy41_rows_lane8_k3", "vj_hy41_rows_lane8_k4"};
    const uint32_t k = uint32_t(l.size());
    const Launch& a = (*l[0])[i];
    if (k < 2u) return false;
    static const char* const q8s4[] = {"", "", "vj_hy41_rows_q8s4_k2", "vj_hy41_rows_q8s4_k3", "vj_hy41_rows_q8s4_k4"};
    const uint32_t W = !std::strcmp(a.kernel, "vj_hy41_q8s_one_l16") ? 16u : !std::strcmp(a.kernel, "vj_hy41_q8s_one_l8") ? 8u : !std::strcmp(a.kernel, "vj_hy41_q8s_one_l4") ? 4u : 0u;
    const auto what = [&](const char* w) { return !std::strcmp(a.what, w); };
    if (W && (what("out") || what("engram kv") || what("dense gate") || what("dense up") || what("dense down"))) {
        Q8sOneKA q[kSiteRowsMax];
        for (uint32_t m = 0; m < k; ++m) {
            const Launch& lm = (*l[m])[i];
            if (lm.gx != a.gx || lm.gy != 1u || !rows_get(lm, q[m]) || q[m].w != q[0].w || q[m].tmp || q[m].mode != kQ8sStore ||
                q[m].rows != q[0].rows || q[m].cols != q[0].cols || q[m].pad != q[0].pad) return false;
        }
        const uint32_t xs = rows_apart(k, [&](uint32_t m) { return q[m].x; }), ys = rows_apart(k, [&](uint32_t m) { return q[m].y; });
        if (xs != (W == 4u ? kDim : kMaxValueCols) || ys < q[0].rows || q[0].cols > kMaxValueCols || q[0].cols % 64u || q[0].rows % 64u || a.gx != q[0].rows / 64u || a.block != W * 64u) return false;
        RowsQ8sKA r{};
        r.w[0] = q[0].w, r.y[0] = q[0].y, r.x = q[0].x, r.y_step[0] = ys, r.nseg = 1u, r.recs = q[0].cols / 64u, r.q = r.recs / W, r.rem = r.recs % W, r.x_step = xs;
        for (uint32_t& e : r.wg_end) e = a.gx;
        for (uint32_t m = 0; m < k; ++m) {
            const Q8sOneKA back{r.w[0], r.x + uint64_t(m) * r.x_step * 4u, r.y[0] + uint64_t(m) * r.y_step[0] * 4u, 0u, a.gx * 64u, r.recs * 64u, kQ8sStore, 0u};
            if (std::memcmp(&back, &q[m], sizeof back)) return false;
        }
        out = rows_put(a, (W == 16u ? q8s16 : W == 8u ? q8s8 : q8s4)[k], a.what, a.gx, W * 64u, r);
        return true;
    }
    if (!std::strcmp(a.what, "ffn out") && !std::strcmp(a.kernel, "vj_hy41_q8_row1_nb8")) {
        Q8Args q[kSiteRowsMax];
        for (uint32_t m = 0; m < k; ++m) if (!rows_get((*l[m])[i], q[m]) || q[m].nseg != 1u || q[m].s[0].w != q[0].s[0].w || q[m].s[0].shape != (8u | 1u << 8 | uint32_t(kQ8Store) << 16 | uint32_t(kFmtQ8) << 24)) return false;
        const uint32_t xs = rows_apart(k, [&](uint32_t m) { return q[m].s[0].x; }), ys = rows_apart(k, [&](uint32_t m) { return q[m].s[0].y; }), rows = q[0].s[0].rows;
        if (xs != kLatent + kInterShare || !ys || rows % 64u) return false;
        RowsLaneKA r{};
        r.w[0] = q[0].s[0].w, r.y[0] = q[0].s[0].y, r.x = q[0].s[0].x, r.y_step[0] = ys, r.nseg = 1u, r.x_step = xs, r.fmt[0] = kFmtQ8, r.mode[0] = kQ8Store;
        for (uint32_t& e : r.wg_end) e = rows / 64u;
        out = rows_put(a, lane8[k], a.what, rows / 64u, 512u, r);
        return true;
    }
    return false;
}
// Attention half: k launches -> one with a grid of rows x groups (core/hy41_rm.hpp, bodies of the one-row kernels). The distances come from the lists, and the
// merged launch is taken only if rm_row gives back the arguments of every row byte for byte. False: the single launches stay.
template <class KA, class Many, class Fill> inline bool rows_rm_as(const std::vector<const std::vector<Launch>*>& l, size_t i, const char* kernel, Many r, Fill fill, Launch& out) {
    const uint32_t k = uint32_t(l.size());
    const Launch& a = (*l[0])[i];
    KA q[kSiteRowsMax];
    for (uint32_t m = 0; m < k; ++m) if (!rows_get((*l[m])[i], q[m])) return false;
    bool even = true;
    const auto step = [&](auto get) {                                        // distance in units of 64 bytes
        const uint64_t d = get(q[1]) - get(q[0]);
        if (d % 64u || d / 64u > UINT32_MAX) even = false;
        return uint32_t(d / 64u);
    };
    r.a = q[0];
    if (!fill(r, q, step) || !even) return false;
    for (uint32_t m = 0; m < k; ++m) { const KA back = rm_row(r, m); if (std::memcmp(&back, &q[m], sizeof back)) return false; }
    out = rows_put(a, kernel, a.what, k, a.block, r), out.gy = a.gx;
    return true;
}
// Far attention has one private region per row, not the shared KV assumed by
// rm_core. The 256-byte RmCoreKA has room for its stride in `unused`.
inline bool is_rmp(const char* name) { return !std::strncmp(name, "vj_hy41_rmp_k", 13); }
inline const char* rmp_name(uint32_t k) {
    static constexpr const char* names[] = {"", "", "vj_hy41_rmp_k2", "vj_hy41_rmp_k3", "vj_hy41_rmp_k4"};
    return k <= 4 ? names[k] : "";
}
inline bool rmp_fits(const RmCoreKA& r, uint32_t k) {
    const BesideKA& a = r.a;
    return k >= 2 && k <= 4 && a.pad == k && a.sparse == 1 && !a.store && !a.sel && !r.closed &&
           a.pos >= kTopPositions-kPool && a.pos < kTopPositions && a.n == a.pos+1 && !a.first &&
           a.sub == 4 && a.blocks == 128 && a.rows == 32 && a.chunks == 3 && a.core == 96 &&
           (a.nh == 10 || a.nh == 11) && a.gate_tiles == 4*a.nh && r.x == kDim/16 &&
           r.unused == far::kRegionBytes/64 && r.qh >= a.nh*kLinRow/16 && r.lat >= a.nh*kKvRank/16 &&
           r.gate_y >= a.gate_tiles*4 && r.tmp >= kBesideTmpBytes/64 && r.done >= kBesideDoneBytes/64;
}
inline uint32_t rmp_groups(const RmCoreKA& r, uint32_t k) {
    return k*64 + rmc_gate_groups(r.a.gate_tiles,k,true,4);
}
inline BesideKA rmp_row(const RmCoreKA& r, uint32_t m) {
    BesideKA b = r.a;
    b.pad = 0;
    // Crossing a pool boundary wraps the causal tail, never the region stride.
    rm_plan(b, far::near_pos(b.pos+m));
    for (unsigned role=0; role<3; ++role) rm_role(b,r,m,role);
    rm_shift(b.cache,r.unused,m);
    return b;
}
inline bool rows_private(const std::vector<const std::vector<Launch>*>& l, size_t i, Launch& out) {
    const uint32_t k = uint32_t(l.size());
    if (k < 2 || k > 4) return false;
    BesideKA q[4];
    for (uint32_t m=0; m<k; ++m) {
        const Launch& x = (*l[m])[i];
        if (std::strcmp(x.kernel,"vj_hy41_lin_beside") || !rows_get(x,q[m]) || x.block != 256 || x.gy != 1 ||
            !q[m].sparse || q[m].store || x.gx != q[m].core+q[m].gate_tiles) return false;
    }
    RmCoreKA r{}; r.a=q[0]; r.a.pad=k;
    const auto stride = [&](uint64_t BesideKA::*field) { return uint32_t((q[1].*field-q[0].*field)/64); };
    r.qh=stride(&BesideKA::qh); r.lat=stride(&BesideKA::lat); r.unused=stride(&BesideKA::cache);
    r.tmp=stride(&BesideKA::tmp); r.done=stride(&BesideKA::done); r.x=stride(&BesideKA::x);
    r.gate_y=stride(&BesideKA::gate_y); r.ik=stride(&BesideKA::ik); r.pool_rope=stride(&BesideKA::pool_rope);
    if (!rmp_fits(r,k)) return false;
    for (uint32_t m=0; m<k; ++m) {
        const auto back = rmp_row(r,m);
        if (std::memcmp(&back,&q[m],sizeof back)) return false;
    }
    const Launch& x = (*l[0])[i];
    out = rows_put(x,rmp_name(k),x.what,rmp_groups(r,k),512,r);
    return true;
}
#define VJ_ROWS_STEP(f) r.f = step([](const auto& z) { return z.f; })
inline bool rows_attn(const std::vector<const std::vector<Launch>*>& l, size_t i, uint64_t closed, Launch& out) {
    const uint32_t k = uint32_t(l.size());
    const Launch& a = (*l[0])[i];
    if (k < 2u || a.gy != 1u) return false;
    if (!std::strcmp(a.kernel, "vj_hy41_lin_in4")) return rows_rm_as<LinInKA>(l, i, "vj_hy41_rm_in4", RmInKA{}, [&](RmInKA& r, const LinInKA*, auto step) {
        r.x = step([](const LinInKA& z) { return z.in.x; }), VJ_ROWS_STEP(qd);
        for (uint32_t s = 0; s < kQ8sMaxSeg; ++s) r.y[s] = step([s](const LinInKA& z) { return z.in.y[s]; });
        return true; }, out);
    if (!std::strcmp(a.kernel, "vj_hy41_lin_qk")) return rows_rm_as<LinQkKA>(l, i, "vj_hy41_rm_qk", RmQkKA{}, [&](RmQkKA& r, const LinQkKA*, auto step) {
        VJ_ROWS_STEP(qd), VJ_ROWS_STEP(rope), VJ_ROWS_STEP(part), VJ_ROWS_STEP(kv), VJ_ROWS_STEP(qa), VJ_ROWS_STEP(qr); return true; }, out);
    if (!std::strcmp(a.kernel, "vj_hy41_q8s_val")) return rows_rm_as<ValuesKA>(l, i, "vj_hy41_rm_val", RmValKA{}, [&](RmValKA& r, const ValuesKA*, auto step) {
        VJ_ROWS_STEP(lat), VJ_ROWS_STEP(gate), VJ_ROWS_STEP(o); return true; }, out);
    if (std::strcmp(a.kernel, "vj_hy41_lin_beside")) return false;
    BesideKA q[kSiteRowsMax];
    for (uint32_t m = 0; m < k; ++m) if (!rows_get((*l[m])[i], q[m]) || q[m].store != q[0].store || q[m].pad || (q[m].store && !q[m].keys)) return false;   // keys 0: striped caches, not for several rows
    if (q[0].store && !closed) return false;
    if (!rows_rm_as<BesideKA>(l, i, "vj_hy41_rm_core", RmCoreKA{}, [&](RmCoreKA& r, const BesideKA*, auto step) {
        VJ_ROWS_STEP(qh), VJ_ROWS_STEP(lat), VJ_ROWS_STEP(sel), VJ_ROWS_STEP(tmp), VJ_ROWS_STEP(done), VJ_ROWS_STEP(x), VJ_ROWS_STEP(gate_y), VJ_ROWS_STEP(ik), VJ_ROWS_STEP(pool_rope); return true; }, out)) return false;
    RmCoreKA r; std::memcpy(&r, out.ka, sizeof r);
    r.a.pad = k, r.closed = closed, out.gy = rm_core_groups(r, k);
    std::memcpy(out.ka, &r, sizeof r);
    return true;
}
#undef VJ_ROWS_STEP
// Switch @share: a merged attention input or core -> the kernel for exactly k rows that reads the shared weights once (vj_hy41_rmk.hip). Same arguments, same words.
// Left as it is if the activations of the rows do not lie kDim floats apart.
inline void rows_share(Launch& x, uint32_t k) {
    static const char* const core[] = {"", "", "vj_hy41_rmk_core_k2", "vj_hy41_rmk_core_k3", "vj_hy41_rmk_core_k4"};
    if (k < 2u || k > 3u) return;                              // MEASURED in few2: 0.1 ms a pass faster at k = 2, 0.3 at 3, 0.5 slower at 4
    RmCoreKA c;                                                // not the input: 24.6 us against 14.4 at k = 4 SIMULATED, too few groups
    if (!std::strcmp(x.kernel, "vj_hy41_rm_core") && rows_get(x, c) && !c.unused && rmk_fits(c.x)) { c.unused = rmk_gate_from(c); std::memcpy(x.ka, &c, sizeof c); x.kernel = core[k]; }
}
// Switch @rmc: a merged attention core -> compact 1D launch (block 512, shared KV cache, vj_hy41_rmc.hip). Same RmCoreKA arguments.
// Takes k = 3, 4 on both sparse and window layers, and k = 2 on window layers (beats rmk at all positions 14/200/500/1200).
inline void rows_rmc(Launch& x, uint32_t k) {
    static const char* const sp[] = {"", "", "vj_hy41_rmc_sp_k2", "vj_hy41_rmc_sp_k3", "vj_hy41_rmc_sp_k4"};
    static const char* const win[] = {"", "", "vj_hy41_rmc_win_k2", "vj_hy41_rmc_win_k3", "vj_hy41_rmc_win_k4"};
    if (k < 2u || k > kRmRows) return;
    RmCoreKA c;
    if (std::strcmp(x.kernel, "vj_hy41_rm_core") || !rows_get(x, c) || c.unused || !rmc_fits(c, k)) return;
    if (c.a.sparse && k < 3u) return;
    x.kernel = c.a.sparse ? sp[k] : win[k];
    x.gx = rmc_groups(c, k);
    x.gy = 1u;
    x.block = 512u;
}
// Switch @rmq: a merged attention Q/K/norm (vj_hy41_rm_qk) -> 1-read-per-weight 1D launch (vj_hy41_rmq.hip). Same RmQkKA arguments.
inline void rows_rmq(Launch& x, uint32_t k) {
    static const char* const qk[] = {"", "", "vj_hy41_rmq_k2", "vj_hy41_rmq_k3", "vj_hy41_rmq_k4"};
    if (k < 2u || k > kRmRows) return;
    RmQkKA q;
    if (std::strcmp(x.kernel, "vj_hy41_rm_qk") || !rows_get(x, q) || !rmq_fits(q, k)) return;
    x.kernel = qk[k];
    x.gx = rmq_groups(q, k);
    x.gy = 1u;
    x.block = 512u;
}
// @kgate: only modify merged copies. Each cached input row may serve several pass lengths.
inline bool rows_early_gate(std::vector<RowLaunch>& out, Launch& core, uint32_t k) {
    if (out.size() < 2 || k < 2 || k > 4) return false;
    auto& prev = out[out.size() - 2];
    Launch& in = prev.x;
    RmInKA i; RmCoreKA c;
    if (prev.rows != k || in.layer != core.layer || std::strncmp(in.kernel, "vj_hy41_rmi_in4_k", 17) ||
        in.kernel[17] != char('0' + k) || in.block != 1024 || in.gy != rmi_pairs(k) ||
        !rows_get(in, i) || !rows_get(core, c) || !rmc_fits(c, k)) return false;
    auto& a = i.a.in; auto& b = c.a;
    const uint32_t n = k == 2 ? 16 : 4;
    if (a.nseg != 2 || in.gx != a.wg_end[1] || in.gx != (kQRank + kKvRow) / 64 || a.x != b.x || i.x != c.x ||
        b.sparse || b.store || b.pad != k || !b.gate_w || !b.gate_y || b.gate_tiles != 4 * b.nh ||
        b.gate_tiles <= n || c.gate_y < 4 * b.gate_tiles || core.gx != rmc_groups(c, k)) return false;
    a.nseg = 3; a.wg_end[2] = in.gx + n;
    a.w[2] = b.gate_w; a.y[2] = b.gate_y; i.y[2] = c.gate_y;
    b.gate_w += uint64_t(n) * 48 * kQ8sRec; b.gate_y += uint64_t(n) * 256; b.gate_tiles -= n;
    if (!rmc_fits(c, k)) return false;
    in.gx = a.wg_end[2]; core.gx = rmc_groups(c, k);
    std::memcpy(in.ka, &i, sizeof i); std::memcpy(core.ka, &c, sizeof c);
    return true;
}
// Switch @in16: q_a+kv_a and values of k rows, two rows a group (vj_hy41_rmi.hip). Same arguments.
inline void rows_rmi(Launch& x, uint32_t k) {
    static const char* const in[] = {"vj_hy41_rmi_in4_k2", "vj_hy41_rmi_in4_k3", "vj_hy41_rmi_in4_k4"}; static const char* const val[] = {"vj_hy41_rmi_val_k2", "vj_hy41_rmi_val_k3", "vj_hy41_rmi_val_k4"};
    if (k < 2u || k > kRmRows || x.gx != k || x.block != 256u) return;
    RmInKA i; RmValKA v;
    if (!std::strcmp(x.kernel, "vj_hy41_rm_in4") && rows_get(x, i) && rmk_fits(i.x)) x.kernel = in[k - 2u], x.block = 1024u;
    else if (!std::strcmp(x.kernel, "vj_hy41_rm_val") && rows_get(x, v) && rmi_val_fits(v.lat)) x.kernel = val[k - 2u], x.block = 512u;
    else return;
    x.gx = x.gy, x.gy = rmi_pairs(k);
}
// Switch @ktrips: the merged launch -> the same work with fewer trips to memory one after the other (vj_hy41_rkt.hip). Same arguments, grid and bits.
inline const std::pair<const char*, const char*>* rows_trips_names(uint32_t& n) {
    static const std::pair<const char*, const char*> all[] = {{"vj_hy41_rm_val", "vj_hy41_rmt_val"}, {"vj_hy41_rm_in4", "vj_hy41_rmt_in4"}, {"vj_hy41_rk_engram", "vj_hy41_rkt_engram"}, {"vj_hy41_rk_engram_rows", "vj_hy41_rkt_engram_rows"},
        {"vj_hy41_rk_argmax", "vj_hy41_rkt_argmax"}, {"vj_hy41_rk_hc_site", "vj_hy41_rkt_close"}};
    n = 6u; return all;
}
struct RowsListView { const std::vector<Launch>& l; struct At { const Launch& x; }; At operator[](size_t i) const { return {l[i]}; } size_t size() const { return l.size(); } };
inline void rows_trips(Launch& x, const std::vector<const std::vector<Launch>*>& l, size_t i) {
    uint32_t n; const auto* t = rows_trips_names(n);
    for (uint32_t j = 0; j < n; ++j) if (!std::strcmp(x.kernel, t[j].first)) {
        if (!std::strcmp(t[j].second, "vj_hy41_rkt_close")) for (const auto* r : l) if (!close_only(RowsListView{*r}, i)) return;      // a mixing whose result is read: the site before the head
        x.kernel = t[j].second; return;
    }
}
inline bool rows_is_trips(const Launch& x) { return !std::strncmp(x.kernel, "vj_hy41_rkt_", 12) || !std::strncmp(x.kernel, "vj_hy41_rmt_", 12); }
inline bool rows_untrips(Launch& x) { uint32_t n; const auto* t = rows_trips_names(n); for (uint32_t j = 0; j < n; ++j) if (!std::strcmp(x.kernel, t[j].second)) { x.kernel = t[j].first; return true; } return false; }
// The way back, for the address check: false if a name is not that of k rows or the launch geometry / first gate group is wrong.
inline bool rows_unshare(Launch& x, uint32_t k) {
    if (!std::strncmp(x.kernel, "vj_hy41_rmq_", 12)) {
        if (k < 2u || k > kRmRows || std::strlen(x.kernel) != 14u || x.kernel[12] != 'k' || x.kernel[13] != char('0' + k)) return false;
        RmQkKA q;
        if (!rows_get(x, q) || !rmq_fits(q, k) || x.gx != rmq_groups(q, k) || x.gy != 1u || x.block != 512u) return false;
        x.kernel = "vj_hy41_rm_qk";
        x.gx = k;
        x.gy = 4u * q.a.nh + 1u;
        x.block = 512u;
        return true;
    }
    if (!std::strncmp(x.kernel, "vj_hy41_rmi_", 12)) {
        const bool in = !std::strncmp(x.kernel, "vj_hy41_rmi_in4_k", 17), val = !std::strncmp(x.kernel, "vj_hy41_rmi_val_k", 17);
        if (k < 2u || k > kRmRows || !(in || val) || std::strlen(x.kernel) != 18u || x.kernel[17] != char('0' + k) || x.gy != rmi_pairs(k) || x.block != (in ? 1024u : 512u)) return false;
        RmInKA i; RmValKA v;
        if (in ? !rows_get(x, i) || !rmk_fits(i.x) || i.a.in.nseg > 3u : !rows_get(x, v) || !rmi_val_fits(v.lat)) return false;
        x.kernel = in ? "vj_hy41_rm_in4" : "vj_hy41_rm_val"; x.gy = x.gx; x.gx = k; x.block = 256u;
        return true;
    }
    if (!std::strncmp(x.kernel, "vj_hy41_rmc_", 12)) {
        if (k < 2u || k > kRmRows || x.kernel[std::strlen(x.kernel) - 1u] != char('0' + k)) return false;
        const bool sp = !std::strncmp(x.kernel, "vj_hy41_rmc_sp_", 15);
        const bool win = !std::strncmp(x.kernel, "vj_hy41_rmc_win_", 16);
        RmCoreKA c;
        if ((!sp && !win) || !rows_get(x, c) || c.unused || c.a.pad != k || (c.a.sparse != 0u) != sp || !rmc_fits(c, k)) return false;
        if (x.gx != rmc_groups(c, k) || x.gy != 1u || x.block != 512u) return false;
        x.kernel = "vj_hy41_rm_core";
        x.gx = k;
        x.gy = rm_core_groups(c, k);
        x.block = 256u;
        return true;
    }
    if (std::strncmp(x.kernel, "vj_hy41_rmk_", 12)) return true;
    if (x.kernel[std::strlen(x.kernel) - 1u] != char('0' + k)) return false;
    if (!std::strncmp(x.kernel, "vj_hy41_rmk_in4_", 16)) { RmInKA i; x.kernel = "vj_hy41_rm_in4"; return rows_get(x, i) && rmk_fits(i.x); }
    RmCoreKA c; if (!rows_get(x, c) || !rmk_fits(c.x) || c.unused != rmk_gate_from(c)) return false;
    c.unused = 0u; std::memcpy(x.ka, &c, sizeof c); x.kernel = "vj_hy41_rm_core"; return true;
}
// Choice of 16 (rows) + list of the experts -> one launch. False: they do not belong together. Counter of the finished rows: behind those of down.
constexpr uint32_t kRowsRtDone = 192u, kRowsDoneBytes = kRowsRtDone + uint32_t(kDownRtDone);      // u32[24] of down, counter of the list, then those of vj_hy41_down_rt_*: a tile, a line
static_assert(kRowsRtDone >= 4u * kDrStrips + 64u && kRowsRtDone % 64u == 0u);
inline bool rows_one_list(Launch& pick, const Launch& list, uint64_t done) {
    SplitPickListKA z{}; RowsListKA q;
    if (std::strcmp(pick.kernel, "vj_hy41_split_pick2_rows") || std::strcmp(list.kernel, "vj_hy41_rows_list") || pick.layer != list.layer || !done || !rows_get(pick, z.r) || !rows_get(list, q)) return false;
    if (z.r.a.ids != q.ids || z.r.ids_step != kExpSlots * 4u || z.r.rows != q.rows || q.experts != kExperts) return false;
    z.list = q.list, z.done = done + 4ull * kDrStrips, z.status = q.status;
    pick = rows_put(pick, "vj_hy41_split_pick2_list", pick.what, pick.gx, pick.block, z);
    return true;
}
// What such a launch touches beyond the choice itself; other launches: nothing.
template <class Need> inline bool rows_more_spans(const Launch& x, Need need) {
    if (std::strcmp(x.kernel, "vj_hy41_split_pick2_list")) return true;
    SplitPickListKA z; return rows_get(x, z) && z.r.rows && z.r.rows <= kDrMaxRows && !(z.done % 4u) && need(z.list, sizeof(DownList)) && need(z.done, 4u) && need(z.status, 4u);
}
// Row m of a merged attention launch as the one-row launch it stands for: the address check runs on these. closed: the counter's address of rm_core, else 0.
inline bool rows_few_row(const Launch& x, uint32_t k, uint32_t m, Launch& one);
inline bool rows_has_one(const Launch& x) { return is_rmp(x.kernel) || rows_is_trips(x) || !std::strncmp(x.kernel, "vj_hy41_rk_", 11) || !std::strncmp(x.kernel, "vj_hy41_rm_", 11) || !std::strncmp(x.kernel, "vj_hy41_rmk_", 12) || !std::strncmp(x.kernel, "vj_hy41_rmc_", 12) || !std::strncmp(x.kernel, "vj_hy41_rmq_", 12) || !std::strncmp(x.kernel, "vj_hy41_rmi_", 12) || !std::strcmp(x.kernel, "vj_hy41_split_first2_rows") || split_first_is_walk(x) || !std::strcmp(x.kernel, "vj_hy41_split_pick2_rows") || !std::strcmp(x.kernel, "vj_hy41_split_pick2_list"); }
inline bool rows_attn_row(const Launch& merged, uint32_t k_rows, uint32_t m, Launch& one, uint64_t& closed) {
    Launch x = merged;
    if (is_rmp(x.kernel)) {
        RmCoreKA r;
        if (m >= k_rows || !rows_get(x,r) || !rmp_fits(r,k_rows) || std::strcmp(x.kernel,rmp_name(k_rows)) ||
            x.gx != rmp_groups(r,k_rows) || x.gy != 1 || x.block != 512) return false;
        const auto b = rmp_row(r,m);
        one = rows_put(x,"vj_hy41_lin_beside",x.what,b.core+b.gate_tiles,256,b); closed=0;
        return true;
    }
    if (rows_is_trips(x) && !rows_untrips(x)) return false;
    if (!rows_unshare(x, k_rows)) return false;
    if (split_first_is_walk(x) && !split_first_unwalk(x)) return false;
    one = x, closed = 0;
    if (!std::strncmp(x.kernel, "vj_hy41_rk_", 11)) return rows_few_row(x, k_rows, m, one);
    if (m >= k_rows || x.gx % k_rows) return false;
    const auto put = [&](const char* kernel, uint32_t gx, const auto& a) { one = rows_put(x, kernel, x.what, gx, x.block, a); return true; };
    if (!std::strcmp(x.kernel, "vj_hy41_rm_in4")) { RmInKA r; return rows_get(x, r) && put("vj_hy41_lin_in4", x.gy, rm_row(r, m)); }
    if (!std::strcmp(x.kernel, "vj_hy41_rm_qk")) { RmQkKA r; return rows_get(x, r) && put("vj_hy41_lin_qk", x.gy, rm_row(r, m)); }
    if (!std::strcmp(x.kernel, "vj_hy41_rm_val")) { RmValKA r; return rows_get(x, r) && put("vj_hy41_q8s_val", x.gy, rm_row(r, m)); }
    // router and choice: the boxes of row m move back to those of row 0, as in the list before rows_shift
    if (!std::strcmp(x.kernel, "vj_hy41_split_first2_rows")) { SplitFirstRowsKA r; return rows_get(x, r) && r.rows == k_rows && put("vj_hy41_split_first2", x.gx / k_rows, split_first_row(r, m)) && rows_shift(one, m, true); }
    if (!std::strcmp(x.kernel, "vj_hy41_split_pick2_rows")) { SplitPickRowsKA r; return rows_get(x, r) && r.rows == k_rows && put("vj_hy41_split_pick2", x.gx / k_rows, split_pick_row(r, m)) && rows_shift(one, m, true); }
    if (!std::strcmp(x.kernel, "vj_hy41_split_pick2_list")) { SplitPickListKA z; return rows_get(x, z) && z.r.rows == k_rows && put("vj_hy41_split_pick2", x.gx / k_rows, split_pick_row(z.r, m)) && rows_shift(one, m, true); }
    if (std::strcmp(x.kernel, "vj_hy41_rm_core")) return false;
    RmCoreKA r; if (!rows_get(x, r) || r.a.pad != x.gx || x.gy != rm_core_groups(r, x.gx)) return false;
    BesideKA b = rm_row(r, m); b.pad = 0, closed = r.closed;
    return put("vj_hy41_lin_beside", b.core + b.store + b.gate_tiles, b);
}
// The small launches (core/hy41_rk.hpp): sites that are not site4, Engram, layer 0, head, inputs. The rows' arguments after rows_shift must be what rk_row makes of row 0,
// byte for byte; else the single launches stay.
struct RkName { const char *one, *rows; };
inline const RkName* rk_name(const char* one, const char* rows) {
    static const RkName all[] = {{"vj_hy41_hc_site", "vj_hy41_rk_hc_site"}, {"vj_hy41_site", "vj_hy41_rk_site"}, {"vj_hy41_engram_rows", "vj_hy41_rk_engram_rows"}, {"vj_hy41_engram_parallel", "vj_hy41_rk_engram"},
        {"vj_hy41_act", "vj_hy41_rk_act"}, {"vj_hy41_begin", "vj_hy41_rk_begin"}, {"vj_hy41_argmax", "vj_hy41_rk_argmax"}, {"vj_hy41_copy", "vj_hy41_rk_copy"}, {"vj_hy41_head_pick", "vj_hy41_rk_pick"},
        {"vj_hy41_head_screen8", "vj_hy41_rk_screen_k2"}, {"vj_hy41_head_screen8", "vj_hy41_rk_screen_k3"}, {"vj_hy41_head_screen8", "vj_hy41_rk_screen_k4"}};
    for (const RkName& n : all) if ((one && !std::strcmp(one, n.one)) || (rows && !std::strcmp(rows, n.rows))) return &n;
    return nullptr;
}
template <class F> inline bool rk_type(const char* one, F f) {               // f(KA{}) with the arguments of the one-row kernel
    if (!std::strcmp(one, "vj_hy41_hc_site")) return f(HcSiteKA{});
    if (!std::strcmp(one, "vj_hy41_site")) return f(SiteKA{});
    if (!std::strcmp(one, "vj_hy41_engram_rows") || !std::strcmp(one, "vj_hy41_engram_parallel")) return f(EngramKA{});
    if (!std::strcmp(one, "vj_hy41_act")) return f(ActKA{});
    if (!std::strcmp(one, "vj_hy41_begin")) return f(BeginKA{});
    if (!std::strcmp(one, "vj_hy41_argmax")) return f(ArgmaxKA{});
    if (!std::strcmp(one, "vj_hy41_copy")) return f(CopyKA{});
    if (!std::strcmp(one, "vj_hy41_head_pick") || !std::strcmp(one, "vj_hy41_head_screen8")) return f(HeadArgs{});
    return false;
}
inline bool rows_few(const std::vector<const std::vector<Launch>*>& l, size_t i, Launch& out) {
    const uint32_t k = uint32_t(l.size());
    const Launch& a = (*l[0])[i];
    const RkName* n = k < 2u || a.gy != 1u ? nullptr : rk_name(a.kernel, nullptr);
    if (!n) return false;
    const bool screen = !std::strcmp(n->one, "vj_hy41_head_screen8");
    return rk_type(n->one, [&](auto zero) {
        using KA = decltype(zero);
        KA q[kSiteRowsMax];
        for (uint32_t m = 0; m < k; ++m) {
            Launch x = (*l[m])[i];
            if (x.gx != a.gx || x.gy != 1u || !rows_shift(x, m) || !rows_get(x, q[m])) return false;
        }
        RkKA<KA> r{};
        if (!rk_make(q[0], q[1], r)) return false;
        r.rows = k;
        for (uint32_t m = 0; m < k; ++m) { const KA back = rk_row(r, m); if (std::memcmp(&back, &q[m], sizeof back)) return false; }
        if constexpr (std::is_same_v<KA, SiteKA>) for (uint32_t m = 0; m < k; ++m) { KA want = site_row_args(q[0], m); if (!q[0].s.partial) want.s.partial = 0; if (std::memcmp(&want, &q[m], sizeof want)) return false; }    // fixed in the kernel
        if constexpr (std::is_same_v<KA, HeadArgs>) {
            if (!q[0].rows || r.step[kRkHeadThr] < head_tiles(q[0].rows) * 4u || r.step[kRkHeadHi] < head_tiles(q[0].rows) * 256u) return false;   // own thresholds and scores per row
            if (screen && r.step[kRkHeadX] != kHeadCols * 4u) return false;      // fixed in the kernel
        }
        static const char* const by_k[] = {"", "", "vj_hy41_rk_screen_k2", "vj_hy41_rk_screen_k3", "vj_hy41_rk_screen_k4"};
        out = rows_put(a, screen ? by_k[k] : n->rows, a.what, screen ? a.gx : k, a.block, r), out.gy = screen ? 1u : a.gx;
        return true;
    });
}
// Row m of such a launch as the one-row launch of the plain list, for the address check.
inline bool rows_few_row(const Launch& x, uint32_t k, uint32_t m, Launch& one) {
    const RkName* n = rk_name(nullptr, x.kernel);
    if (!n || m >= k) return false;
    const bool screen = !std::strcmp(n->one, "vj_hy41_head_screen8");
    if (screen ? x.gy != 1u || !x.gx || uint32_t(x.kernel[std::strlen(x.kernel) - 1u] - '0') != k : x.gx != k || !x.gy) return false;
    return rk_type(n->one, [&](auto zero) {
        using KA = decltype(zero);
        RkKA<KA> r;
        if (!rows_get(x, r) || r.rows != k) return false;
        const KA row_m = rk_row(r, m);
        if constexpr (std::is_same_v<KA, SiteKA>) {
            KA want = site_row_args(r.a, m); if (!r.a.s.partial) want.s.partial = 0;
            if (std::memcmp(&want, &row_m, sizeof want)) return false;
        }
        if constexpr (std::is_same_v<KA, HeadArgs>) {
            if (!r.a.rows || r.step[kRkHeadThr] < head_tiles(r.a.rows) * 4u || r.step[kRkHeadHi] < head_tiles(r.a.rows) * 256u) return false;
            if (screen && r.step[kRkHeadX] != kHeadCols * 4u) return false;
        }
        one = rows_put(x, n->one, x.what, screen ? x.gx : x.gy, x.block, row_m);
        return rows_shift(one, m, true);
    });
}
// Launches i (gate/up) and i + 1 (down) of all rows -> list of the distinct experts, gate/up once per expert, down once per expert. False: another format or shape.
inline bool rows_experts(const std::vector<const std::vector<Launch>*>& l, size_t i, const RowsExperts& e, Launch out[3]) {
    const uint32_t k = uint32_t(l.size());
    if (k < 2u || i + 1u >= l[0]->size()) return false;
    const Launch &a = (*l[0])[i], &b = (*l[0])[i + 1u];
    if (std::strcmp(a.what, "expert gate/up") || std::strcmp(b.what, "expert down") || a.layer != b.layer) return false;
    struct Pair { const char *one, *rows; };
    static const Pair gu[] = {{"vj_hy41_gu_row1_iq4xs", "vj_hy41_gu_rows_iq4xs"}, {"vj_hy41_gu_row1_iq3s", "vj_hy41_gu_rows_iq3s"}, {"vj_hy41_gu_unit_iq2s", "vj_hy41_gu_rows_iq2s"},
                              {"vj_hy41_gu_unit_iq3xxs", "vj_hy41_gu_rows_iq3xxs"}, {"vj_hy41_gu_unit_iq2xxs", "vj_hy41_gu_rows_iq2xxs"}};
    static const Pair dn[] = {{"vj_hy41_down_row1_iq4xs", "vj_hy41_down_rows_iq4xs"}, {"vj_hy41_down_row1_iq3s", "vj_hy41_down_rows_iq3s"}, {"vj_hy41_down_unit_iq3xxs", "vj_hy41_down_rows_iq3xxs"}};
    const char *g = nullptr, *d = nullptr;
    const bool s64 = !std::strncmp(a.kernel, "vj_hy41_gu_s64_", 15);          // arm gu64: other weight order, other kernel, the same list and the same output for down
    if (s64) g = gu_s64_rows_kernel(gate_fmt(a.layer), up_fmt(a.layer));
    for (const Pair& p : gu) if (!std::strcmp(p.one, a.kernel)) g = p.rows;
    for (const Pair& p : dn) if (!std::strcmp(p.one, b.kernel)) d = p.rows;
    // Arm downsl: down weights in tiles of 64 rows. The kernels of several rows for that order, never those above: each reads the other order as nonsense.
    const uint32_t df = down_fmt(a.layer);
    const bool sl = !std::strncmp(a.kernel, "vj_hy41_gu_s64_sl_", 18);
    if (sl) d = down_sl_kernel(df, false) && !std::strcmp(b.kernel, down_sl_kernel(df, false)) ? down_rt_kernel(df) : nullptr;
    if (!g || !d) return false;
    GuArgs x[kSiteRowsMax]; DownArgs y[kSiteRowsMax];
    if (sl) for (uint32_t m = 0; m < k; ++m) {
        GuLutSlArgs z; DownSlArgs t;
        if (!rows_get((*l[m])[i], z) || z.abi != kGuLutSlAbi || !rows_get((*l[m])[i + 1u], t) || t.abi != kDownSlAbi || t.qa != z.qa || t.stride != down_rt_stride(df) || !e.part64 || !e.sync64) return false;
        x[m] = {}; x[m].w = z.w, x[m].ids = z.ids, x[m].u = z.u, x[m].stride = z.stride, x[m].clamp = z.clamp, x[m].abi = kExpAbi;
        y[m] = {}; y[m].w = t.w, y[m].ids = t.ids, y[m].wt = z.wt, y[m].out = t.out, y[m].stride = t.stride, y[m].abi = kExpAbi;
    }
    else if (s64) for (uint32_t m = 0; m < k; ++m) {
        GuLutArgs z; if (!rows_get((*l[m])[i], z) || z.abi != kGuLutAbi || !e.part64 || !e.sync64) return false;
        x[m] = {}; x[m].w = z.w, x[m].ids = z.ids, x[m].u = z.u, x[m].a = z.a, x[m].stride = z.stride, x[m].clamp = z.clamp, x[m].abi = kExpAbi;
    }
    for (uint32_t m = 0; m < k; ++m) if ((!s64 && !rows_get((*l[m])[i], x[m])) || (!sl && !rows_get((*l[m])[i + 1u], y[m])) || x[m].w != x[0].w || y[m].w != y[0].w || x[m].stride != x[0].stride || y[m].stride != y[0].stride ||
        x[m].abi != kExpAbi || y[m].abi != kExpAbi || y[m].a != x[m].a || y[m].ids != x[m].ids) return false;
    const uint32_t us = rows_apart(k, [&](uint32_t m) { return x[m].u; }), os = rows_apart(k, [&](uint32_t m) { return y[m].out; });
    if (us < kDownUnits || os < kDownUnits || rows_apart(k, [&](uint32_t m) { return x[m].ids; }) != kExpSlots || rows_apart(k, [&](uint32_t m) { return y[m].wt; }) != kExpSlots) return false;
    if (!e.list || !e.x || !e.boost || !e.part || !e.done || !e.status) return false;
    out[0] = rows_put(a, "vj_hy41_rows_list", "expert list", 1u, 64u, RowsListKA{x[0].ids, e.list, e.status, k, kExperts});
    out[1] = rows_put(a, g, a.what, kGrGroups, kGrThreads, GuRowsKA{x[0].w, e.list, x[0].u, y[0].wt, e.x, e.boost, x[0].stride, us, k, kGuRowsAbi, x[0].clamp, 0u});
    if (s64) {
        const uint32_t grid = gu_s64_rows_grid(gate_fmt(a.layer), up_fmt(a.layer));
        out[1] = rows_put(a, g, a.what, grid, kGuS64RowsThreads, GuS64RowsKA{x[0].w, e.list, x[0].u, y[0].wt, e.part64, e.sync64, 0u, e.x, e.boost, x[0].stride, us, x[0].clamp, k, grid, kGuS64RowsAbi});
    }
    out[2] = rows_put(b, d, b.what, kDrGroups, kDrWaves * 64u, DownRowsKA{y[0].w, e.list, e.x, e.boost, e.part, e.done, y[0].out, y[0].stride, os, k, kDownRowsAbi});
    if (sl) out[2] = rows_put(b, d, b.what, kDownRtGroups, kDownRtThreads, DownRowsKA{y[0].w, e.list, e.x, e.boost, e.part, e.done + kRowsRtDone, y[0].out, y[0].stride, os, k, kDownRtAbi});
    return true;
}
// Expert gate/up of k rows in tiles of 64 -> the form *_o: same arguments but the number of groups. Any other launch stays as it is.
inline void rows_once(Launch& x, uint32_t k) {
    const char* n = std::strncmp(x.kernel, "vj_hy41_gu_s64_rows_", 20) ? nullptr : gu_s64_once_kernel(x.kernel);
    GuS64RowsKA a;
    if (!n || !rows_get(x, a) || a.rows != k) return;
    a.grid_wgs = gu_s64_once_grid(k);
    x = rows_put(x, n, x.what, a.grid_wgs, kGuS64RowsThreads, a);
}
// Every span that a merged launch may touch. need(address, bytes) refuses what is not one buffer of the card. False: not a merged launch.
// ffn_out with the form that touches its activations early: same arguments, same grid.
inline void rows_touch(Launch& x) {
    for (const auto& n : {std::pair{"vj_hy41_rows_lane8_k2", "vj_hy41_rows_lane8t_k2"}, {"vj_hy41_rows_lane8_k3", "vj_hy41_rows_lane8t_k3"}, {"vj_hy41_rows_lane8_k4", "vj_hy41_rows_lane8t_k4"}}) if (!std::strcmp(x.kernel, n.first)) { x.kernel = n.second; return; }
}
template <class Need> inline bool rows_spans(const Launch& x, Need need) {
    const auto k_of = [&] { return uint32_t(x.kernel[std::strlen(x.kernel) - 1u] - '0'); };
    if (!std::strncmp(x.kernel, "vj_hy41_rows_q8s", 16)) {
        RowsQ8sKA a; if (!rows_get(x, a) || a.nseg != 1u || x.gx != a.wg_end[0]) return false;
        const uint32_t k = k_of();
        return need(a.w[0], uint64_t(x.gx) * a.recs * kQ8sRec) && need(a.x, (uint64_t(k - 1u) * a.x_step + a.recs * 64u) * 4u) && need(a.y[0], (uint64_t(k - 1u) * a.y_step[0] + x.gx * 64u) * 4u);
    }
    if (!std::strncmp(x.kernel, "vj_hy41_rows_lane8", 18)) {
        RowsLaneKA a; if (!rows_get(x, a) || a.nseg != 1u || x.gx != a.wg_end[0]) return false;
        const uint32_t k = k_of();
        return need(a.w[0], uint64_t(x.gx) * 64u * dense_unit_bytes(8u, kFmtQ8)) && need(a.x, uint64_t(k) * a.x_step * 4u) && need(a.y[0], (uint64_t(k - 1u) * a.y_step[0] + x.gx * 64u) * 4u);
    }
    if (!std::strcmp(x.kernel, "vj_hy41_rows_list")) { RowsListKA a; return rows_get(x, a) && a.rows && a.rows <= kDrMaxRows && a.experts == kExperts && need(a.ids, a.rows * 64ull) && need(a.list, sizeof(DownList)) && need(a.status, 4u); }
    if (!std::strncmp(x.kernel, "vj_hy41_gu_s64_rows_", 20)) {
        GuS64RowsKA a; return rows_get(x, a) && a.rows && a.rows <= kDrMaxRows && a.abi == kGuS64RowsAbi && a.grid_wgs == x.gx && x.block == kGuS64RowsThreads && !a.a && (x.kernel[std::strlen(x.kernel) - 1u] != 'o' || x.gx == gu_s64_once_grid(a.rows)) && need(a.w, uint64_t(kExperts) * a.stride) &&
            need(a.list, sizeof(DownList)) && need(a.u, (uint64_t(a.rows - 1u) * a.u_step + kDownUnits) * 4u) && need(a.wt, a.rows * 64ull) && need(a.part, kGuS64RowsPartBytes) && need(a.sync, kGuS64RowsSyncBytes) &&
            need(a.x, kDrX) && need(a.boost, kDrBoost);
    }
    if (!std::strncmp(x.kernel, "vj_hy41_gu_rows_", 16)) {
        GuRowsKA a; return rows_get(x, a) && a.rows && a.rows <= kDrMaxRows && need(a.w, uint64_t(kExperts) * a.stride) && need(a.list, sizeof(DownList)) && need(a.u, (uint64_t(a.rows - 1u) * a.u_step + kDownUnits) * 4u) &&
            need(a.wt, a.rows * 64ull) && need(a.x, kDrX) && need(a.boost, kDrBoost);
    }
    if (!std::strncmp(x.kernel, "vj_hy41_down_rt_", 16)) {
        DownRowsKA a; const uint32_t f = down_fmt(x.layer);
        return rows_get(x, a) && down_rt_kernel(f) && !std::strcmp(x.kernel, down_rt_kernel(f)) && x.gy == 1u && down_rt_spans(a, f, kExperts, x.gx, x.block, need);
    }
    if (!std::strncmp(x.kernel, "vj_hy41_down_rows_", 18)) {
        DownRowsKA a; return rows_get(x, a) && a.rows && a.rows <= kDrMaxRows && need(a.w, uint64_t(kExperts) * a.stride) && need(a.list, sizeof(DownList)) && need(a.x, kDrX) && need(a.boost, kDrBoost) && need(a.part, kDrPart) &&
            need(a.done, 4u * kDrStrips) && need(a.out, (uint64_t(a.rows - 1u) * a.y_step + kDownUnits) * 4u);
    }
    return false;
}
// lists[m]: patched list of row m (position pos + m, equal tags), before rows_shift. barrier: that of the plain list.
inline bool rows_merge(const std::vector<const std::vector<Launch>*>& lists, const std::vector<uint8_t>& barrier, const RowsOpts& o, std::vector<RowLaunch>& out, std::string* why) {
    const uint32_t k = uint32_t(lists.size());
    const auto fail = [&](const std::string& s) { if (why) *why = s; return false; };
    out.clear();
    if (!k || k > kSiteRowsMax) return fail("rows");
    const size_t n = lists[0]->size();
    if (barrier.size() != n) return fail("barriers");
    out.reserve(n * k);
    for (const auto* l : lists) if (l->size() != n) return fail("lists of different length");
    for (size_t i = 0; i < n; ++i) {
        const Launch& a = (*lists[0])[i];
        for (uint32_t m = 1; m < k; ++m) {
            const Launch& b = (*lists[m])[i];
            if (std::strcmp(a.kernel, b.kernel) || a.bytes != b.bytes || a.layer != b.layer || a.block != b.block) return fail(std::string("rows differ at ") + a.kernel);
        }
        if (!std::strcmp(a.kernel, "vj_hy41_site4_send")) {                 // one launch for all rows, also for one row: the plain form with lines would use the cells of row 1
            Launch x = a;
            if (k == 1u && o.one_mix && o.lines && !o.relay_one) {            // @oneplain: the site of the plain step, lines in the places of the rows form
                if (!site_one_plan(x)) return fail("mixing site of one row");
                out.push_back({x, barrier[i] != 0, 1, 0, uint32_t(i)});
                continue;
            }
            if (!site_rows_plan(x, k, o.lines, o.relay && (k >= kSiteRelayFrom || o.relay_one) ? 2 : o.duo ? 1 : 0)) return fail("mixing site");
            SiteKA z; std::memcpy(&z, x.ka, sizeof z);
            for (uint32_t m = 1; m < k; ++m) {                              // row m of the lists is what the kernel makes of row 0
                SiteKA want = site_row_args(z, m), have; std::memcpy(&have, (*lists[m])[i].ka, sizeof have);
                have.s.M = want.s.M;
                Launch y = a; std::memcpy(y.ka, &have, sizeof have); if (!rows_shift(y, m)) return fail("site boxes");
                if (std::memcmp(y.ka, &want, sizeof want)) return fail("mixing site: row buffers not behind each other");
            }
            out.push_back({x, barrier[i] != 0, uint8_t(k), 0, uint32_t(i)});
            continue;
        }
        Launch many[3];
        if (o.dense && rows_dense(lists, i, many[0])) { if (o.touch) rows_touch(many[0]); out.push_back({many[0], barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue; }
        if (o.split && k > 1u && rows_split(lists, i, many[0])) { if (o.walk && !std::strcmp(many[0].kernel, "vj_hy41_split_first2_rows") && !split_first_walk(many[0], o.walk)) return fail("router, down and shared gate/up in one pass"); out.push_back({many[0], barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue; }
        static const bool private_kv = [] { const char* v = std::getenv("VJ_HY41_RMP"); return v && !std::strcmp(v,"1"); }();
        if (private_kv && o.attn && o.rmc && !std::strcmp(a.kernel,"vj_hy41_lin_beside") && rows_private(lists,i,many[0])) {
            out.push_back({many[0], barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue;
        }
        if (o.attn && rows_attn(lists, i, o.closed, many[0])) { if (o.rmc) rows_rmc(many[0], k); if (o.rmq) rows_rmq(many[0], k); if (o.in16) rows_rmi(many[0], k); if (o.share) rows_share(many[0], k); if (o.trips) rows_trips(many[0], lists, i);
            if (o.kgate && !std::strncmp(many[0].kernel, "vj_hy41_rmc_win_", 16) && !rows_early_gate(out, many[0], k)) return fail("@kgate: unexpected window pair");
            out.push_back({many[0], barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue; }
        if (o.few && rows_few(lists, i, many[0])) { if (o.trips) rows_trips(many[0], lists, i); out.push_back({many[0], barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue; }
        if (o.experts && rows_experts(lists, i, o.e, many)) {
            if (o.pair && !std::strcmp(many[2].kernel, "vj_hy41_down_rows_iq4xs")) many[2].kernel = "vj_hy41_down_rows_iq4xs_p";   // same arguments, same grid
            if (o.once) rows_once(many[1], k);
            bool joined = false;
            if (o.onelist) for (size_t p = out.size(); p-- && !joined && out[p].x.layer == a.layer;) joined = rows_one_list(out[p].x, many[0], o.e.done);
            for (uint32_t j = joined ? 1u : 0u; j < 3u; ++j) out.push_back({many[j], true, uint8_t(j ? k : 0u), 0, uint32_t(j == 2u ? i + 1u : i)});   // the list belongs to no plain launch: 0 rows
            ++i;
            continue;
        }
        if (far::rows_pack(lists, i, many[0])) { out.push_back({many[0], barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue; }
        if (!std::strcmp(a.kernel, "vj_hy41_stripe_scan") && far::direct_shape(lists, i)) {
            for (uint32_t m = 0; m < k; m += far::direct_width()) {
                const uint32_t count = std::min(k - m, far::direct_width());
                Launch x;
                if (!far::direct_launch(lists, i, m, count, x)) return fail("direct scan arguments");
                out.push_back({x, true, uint8_t(count), uint8_t(m), uint32_t(i)});
            }
            continue;
        }
        const bool order = o.serial || rows_in_order(a);
        for (uint32_t m = 0; m < k; ++m) {
            Launch x = (*lists[m])[i];
            if (!rows_shift(x, m)) return fail(std::string("no row form for ") + x.kernel);
            out.push_back({x, m ? order : barrier[i] != 0, 1, uint8_t(m), uint32_t(i)});
        }
    }
    if (o.engram3 && k > 1u && !rows_engram3(out, k, *o.engram3)) return fail("engram3: the merged list has not the expected launches");
    return true;
}
}  // namespace vegajet::hy41
