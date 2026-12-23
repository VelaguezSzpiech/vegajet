// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// DS41 batched-verify wo_b + attention AllReduce fusion (VJ_DS41_VERIFY_AR_V6=1, M=2..12, opt-in, default OFF).
//
// Host peephole over one rank's emitted BatchDispatch run. It rewrites exactly the adjacent pair
//     [i]   vj_verify_dense_v5_m{4,6,12}_w4a4  (plain DualArgs, rows_a = D, rows_b = 0, flags = 0, y_a = P)
//     [i+1] vj_ds41_verify_ar_post_v5[_opt] (BAR0 + SYSTEM collective, 40 x 256, ArArgs.partial = P, Mega)
// Under VJ_DS41_VERIFY_BAR0_INT8=1 the fused consumer is the _i8 twin, which reuses the exact
// v5::i8 128-column symmetric block-scaled INT8 wire (144 B RX slot, 132 B pushed per tile).
// into one vj_ds41_verify_wob_ar_v6_m{4,6,12} packet (40 x 1024, kernarg = {ArArgs, DualArgs}). The AR packet's
// collective metadata (barrier, SYSTEM scope, BAR0 flag / epoch / tiles / VA / UC) is carried over verbatim
// and ArArgs stays at offset 0, so the template cache's Bar0 epoch patch (offset 120) keeps working.
// Anything else -- W4A8/Q8, fused-quant or paired dense, a patch on the dense
// packet, a K that is not a whole number of 1024-column slices, MoE/combine ARs -- is left byte-identical.
// The decision depends only on the packet structure that every rank emits identically.
#include "core/ds41_verify_ultra.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_wob_ar_v6_i8.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vjwar7 {
inline constexpr const char* symbols[] = {"vj_ds41_verify_wob_ar_v7_m4", "vj_ds41_verify_wob_ar_v7_m6",
                                          "vj_ds41_verify_wob_ar_v7_m12"};
inline bool env_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_AR_V7");
    return v && !std::strcmp(v, "1");
}
// Only exact widths. Both peepholes must recognize the same consumer;
// otherwise enabling V7 would silently disable wo_a + quant fusion.
inline uint64_t lookup(const std::map<std::string, uint64_t>& km, uint32_t M) {
    if ((M != 4 && M != 6 && M != 12) || !env_on()) return 0;
    auto it = km.find(symbols[M == 4 ? 0 : M == 6 ? 1 : 2]);
    return it == km.end() ? 0 : it->second;
}
} // namespace vjwar7

namespace vjwar6 {
inline bool env_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_AR_V6");
    return v && !std::strcmp(v, "1");
}

struct Kernels {
    uint64_t dense = 0, ar = 0, ar_opt = 0, fused = 0, prep = 0;
    bool any() const { return dense && fused && (ar || ar_opt); }
};
inline Kernels kernels(const std::map<std::string, uint64_t>& km, uint32_t M) {
    Kernels r;
    if (M < b::kMinM || M > kMaxM) return r;
    const auto get = [&](const char* name) {
        const auto it = name ? km.find(name) : km.end();
        return it == km.end() ? uint64_t{0} : it->second;
    };
    const bool ultra = vjultra::active(M);
    r.dense = get(M == 1 ? vjsol::dense_m1[kW4A4] : ultra ? (M == 2 ? vjsol::dense_m2[kW4A4] : vjultra::dense3[kW4A4])
                        : M > narrow::kMaxM ? vjburst::dense[kW4A4] : vjsol::dense[M > 4u][kW4A4]);
    if (bar0_i8_on()) {
        // Format-matched INT8 pair only: require V5 INT8 input and V6 INT8 fused output.
        // Never absorb M1 raw-quant prep (vj_ds41_verify_wob_ar_v6_i8 validates raw=false)
        // and never fall through to FP16 V6/V7/ultra for an INT8 packet.
        r.ar = get(sp::kArV5I8Kernel);
        r.ar_opt = 0;
        r.fused = get(i8_symbol(M));
        r.prep = 0;
        return r;
    }
    r.ar = get(sp::kArV5Kernel);
    r.ar_opt = get(sp::kArV5OptKernel);
    r.fused = vjwar7::lookup(km, M);
    if (!r.fused) r.fused = get(ultra ? vjultra::ar[M - 2] : symbol(M));
    if (ultra || M == 1) r.prep = get(vjsol::prep);
    return r;
}

template <class Dispatch> bool dense_wob(const Dispatch& d, const Kernels& k, vjsol::DualArgs* a) {
    if (!d.kernel_object || d.kernel_object != k.dense || d.system_collective || d.bar0_collective ||
        d.bar0_tropical || d.grid_y != 1u || d.grid_z != 1u || d.wg_x != vjsol::threads || d.wg_y != 1u ||
        d.wg_z != 1u || d.kernarg_bytes != sizeof(vjsol::DualArgs))
        return false;
    std::memcpy(a, d.kernarg, sizeof(*a));
    return d.grid_x == vjsol::grid(*a) * vjsol::threads;
}
template <class Dispatch> bool ar_post(const Dispatch& d, const Kernels& k, sp::ArArgs* a) {
    if (!d.kernel_object || (d.kernel_object != k.ar && d.kernel_object != k.ar_opt) || !d.barrier ||
        !d.system_collective || !d.bar0_collective || d.bar0_tropical || d.bar0_tiles != kTiles ||
        d.grid_x != kTiles * sp::kArV5Threads || d.grid_y != 1u || d.grid_z != 1u ||
        d.wg_x != sp::kArV5Threads || d.wg_y != 1u || d.wg_z != 1u || d.kernarg_bytes != sizeof(sp::ArArgs))
        return false;
    std::memcpy(a, d.kernarg, sizeof(*a));
    return true;
}

inline bool overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    if (!a || !b || !an || !bn) return false;
    return a <= b ? (b - a) < an : (a - b) < bn;
}
// In one dispatch, tile t's HC epilogue (in-place [M][4][D] FP32 update) and FP32 partial stores can run
// while other tiles still read the dense operands, and peers write our receive bank during our dense phase.
// The two-kernel order never overlapped those, so require every live write range to be disjoint from every
// dense operand (and from each other).
inline bool disjoint(const Args& f) {
    const auto& d = f.d;
    const auto& r = f.ar;
    const uint64_t M = r.M, nb = d.cols / 32u;
    const auto tok = [M](uint64_t stride, uint64_t image) { return (M - 1u) * stride + image; };
    const uint64_t hc_n = r.hc ? 16ull * M * b::kDim : 0u, y_n = 4ull * M * b::kDim;
    const uint64_t rx_n = 2ull * b::kTp * M * b::kDim * sizeof(uint16_t);
    const std::pair<uint64_t, uint64_t> reads[] = {
        {d.x, tok(d.x_tok_bytes, d.flags ? 4u * d.cols : d.cols / 2u)}, {d.xs, tok(d.xs_tok_bytes, nb * 8u)},
        {d.w_a, uint64_t(d.rows_a) * d.cols / 2u}, {d.ws_a, uint64_t(d.rows_a) * nb * 2u},
        {r.post, 16u * M}, {r.comb, 64u * M}};
    const std::pair<uint64_t, uint64_t> writes[] = {{r.hc, hc_n}, {d.y_a, y_n}, {r.rx, rx_n}};
    for (const auto& w : writes) {
        for (const auto& x : reads)
            if (overlap(w.first, w.second, x.first, x.second)) return false;
        for (const auto& v : writes)
            if (&v != &w && overlap(w.first, w.second, v.first, v.second)) return false;
    }
    return true;
}

// Only absorb the private, immediately consumed v5 scratch image. Match the
// complete prepare() layout, not merely the input VA. Keep the two-packet
// fusion when a raw operand might alias a concurrent write.
template <class Dispatch> bool absorb_quant(const Dispatch& p, const Kernels& k, Args& f) {
    if (!k.prep || p.kernel_object != k.prep || p.kernarg_bytes != sizeof(vjsol::Quant) ||
        p.system_collective || p.bar0_collective || p.bar0_tropical || p.wg_x != vjsol::quant_threads ||
        p.wg_y != 1 || p.wg_z != 1 || p.grid_z != 1 || p.grid_y != f.d.M ||
        p.grid_x != f.d.cols / vjsol::quant_cols * vjsol::quant_threads) return false;
    vjsol::Quant q;
    std::memcpy(&q, p.kernarg, sizeof q);
    Args raw = f;
    auto& d = raw.d;
    d.flags = vjdensev3::kFuseQ;
    d.x = q.src; d.x_tok_bytes = q.stride;
    d.xs = 0; d.xs_tok_bytes = 0;
    if (!supported(raw, d.M, true) || !disjoint(raw)) return false;
    auto image = d;
    const auto expected = vjsol::prepare(image, f.d.x);
    if (std::memcmp(&q, &expected, sizeof q) || std::memcmp(&image, &f.d, sizeof image) ||
        overlap(q.src, uint64_t(q.M - 1) * q.stride + 4u * q.cols, q.q, uint64_t(q.M) * q.cols * 3 / 4)) return false;
    f = raw;
    return true;
}

// Fuse every eligible pair in ds[begin..]. `patches` index packets relative to `begin` (as in
// vjtf::fuse_run) and are remapped; a pair whose dense packet carries a patch is never fused.
// Returns the number of removed packets (0 = nothing changed).
template <class Dispatch, class Patch, class IsCoprune>
uint32_t fuse_run(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>* patches, const Kernels& k,
                  uint32_t M, IsCoprune is_coprune) {
    if (begin >= ds.size() || M < b::kMinM || M > kMaxM || !k.any()) return 0;
    static_assert(sizeof(Args) <= sizeof(Dispatch::kernarg), "fused kernarg fits the inline packet");
    const size_t n = ds.size() - begin;
    std::vector<uint8_t> patched(n, 0);
    if (patches)
        for (const auto& p : *patches) {
            if (p.packet < n) patched[p.packet] = 1;
            if (is_coprune(p) && p.down_packet < n) patched[p.down_packet] = 1;
        }
    std::vector<size_t> remap(n, 0);
    std::vector<Dispatch> out;
    out.reserve(n);
    const uint32_t width = M == 1 ? 1u : M <= 4u ? 4u : M <= narrow::kMaxM ? narrow::kMaxM : kMaxM;
    uint32_t removed = 0;
    for (size_t i = 0; i < n;) {
        Args f{};
        if (i + 1u < n && !patched[i] && dense_wob(ds[begin + i], k, &f.d) && ar_post(ds[begin + i + 1u], k, &f.ar) &&
            supported(f, width) && f.ar.M == M && disjoint(f)) {
            if (i && !patched[i - 1] && absorb_quant(out.back(), k, f)) {
                // The old prep's remap already names the slot about to be reused.
                out.pop_back();
                ++removed;
            }
            Dispatch fused = ds[begin + i + 1u];  // keep every collective / fence field of the AR packet
            fused.kernel_object = k.fused;
            fused.grid_x = kTiles * kThreads;
            fused.grid_y = 1u; fused.grid_z = 1u;
            fused.wg_x = kThreads; fused.wg_y = 1u; fused.wg_z = 1u;
            std::memset(fused.kernarg, 0, sizeof(fused.kernarg));
            std::memcpy(fused.kernarg, &f, sizeof(f));
            fused.kernarg_bytes = sizeof(f);
            remap[i] = remap[i + 1u] = out.size();
            out.push_back(fused);
            ++removed;
            i += 2u;
        } else {
            remap[i] = out.size();
            out.push_back(ds[begin + i]);
            ++i;
        }
    }
    if (!removed) return 0;
    ds.resize(begin);
    ds.insert(ds.end(), out.begin(), out.end());
    if (patches)
        for (auto& p : *patches) {
            if (p.packet < n) p.packet = remap[p.packet];
            if (is_coprune(p) && p.down_packet < n) p.down_packet = remap[p.down_packet];
        }
    return removed;
}
} // namespace vjwar6
