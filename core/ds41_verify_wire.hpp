// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_wob_ar_v6_i8.hpp"
#include "ops/kernels/vj_ds41_engram_batch_gather.hpp"
#include <map>
#include <string>

namespace ds41wire {
namespace sp = vjds41split;
namespace b = vjds41batch;
// Release gate checks this diagnostic too: pre-guard binaries knew the same kernel names.
inline constexpr char mismatch[] = "DS41 INT8 wire v1: missing or inconsistent attention/DOWN protocol or epoch";
constexpr uint32_t limit = 1u << 29;
constexpr bool room(uint32_t last, uint64_t count) {
    return last < limit && count < limit - last;
}
inline uint32_t next(uint32_t& last) {
    if (!room(last, 1)) return 0; // invalid, never reset a live stream
    return ++last;
}
constexpr bool compatible(bool i8, bool ep3) { return !(i8 && ep3); }
constexpr bool admitted(uint32_t m, bool ep3, bool v5, bool split, bool fitq) {
    return compatible(true, ep3) && v5 && split && m && m <= sp::kArV5MaxM && !(fitq && m == 1);
}
using Map = std::map<std::string, uint64_t>;
struct Bindings {
    uint64_t ar, combine, fused;
    bool valid() const { return ar && combine && fused && ar != combine && ar != fused && combine != fused; }
};
inline Bindings bindings(const Map& km, uint32_t m) {
    const auto get = [&](const char* name) {
        const auto it = name ? km.find(name) : km.end();
        return it == km.end() ? uint64_t{} : it->second;
    };
    return {get(sp::kArV5I8Kernel), get(sp::kCombineV5I8Kernel), get(vjwar6::i8_symbol(m))};
}
template<class Rank>
bool ready(const Rank& st, uint32_t m) {
    const auto rx = st.ds41_verify_boundary_rx;
    const auto bytes = sp::ar_v5_i8_rx_bytes(m);
    return m && m <= sp::kArV5MaxM && m <= st.batch_M && m <= st.hybrid_verify_rows && st.flag &&
           !(st.flag & 3u) && rx && !(rx & 15u) && rx <= UINT64_MAX - bytes &&
           st.ds41_verify_boundary_rx_bytes >= bytes && bindings(st.ds41_verify_k, m).valid();
}
// Resolve object addresses locally. Only the resulting protocol tuple crosses ranks.
enum class Kind { Other, Attention, FusedAttention, Down, Combine, Gather, BatchGather };
struct Wire {
    Kind kind = Kind::Other;
    uint32_t m = 0, pitch = 0, tiles = 0, epoch = 0;
    bool operator==(const Wire& w) const {
        return kind == w.kind && m == w.m && pitch == w.pitch && tiles == w.tiles && epoch == w.epoch;
    }
};
template<class Ranks, class Packets>
bool agree(const Ranks& ranks, const Packets& packets, uint32_t m, size_t attention, size_t down, uint32_t previous) {
    namespace eg = vegajet::engram_gather;
    if (ranks.size() != b::kTp || packets.size() != b::kTp || !attention || !down) return false;
    Bindings ids[b::kTp]{};
    for (size_t t = 0; t < b::kTp; ++t) {
        ids[t] = bindings(ranks[t].ds41_verify_k, m);
        if (!ids[t].valid() || packets[t].size() != packets[0].size()) return false;
    }
    for (size_t i = 0; i < packets[0].size(); ++i) {
        Wire first{};
        for (size_t t = 0; t < b::kTp; ++t) {
            const auto& d = packets[t][i];
            const auto& k = ids[t];
            const auto ko = d.kernel_object;
            if (!ko) return false;
            const bool fused = ko == k.fused;
            Wire w{};
            if (ko == k.ar || ko == k.combine || fused) {
                sp::ArArgs a{};
                const auto threads = fused ? vjwar6::kThreads : sp::kArV5Threads;
                if (!d.barrier || !d.system_collective || !d.bar0_collective || d.bar0_tropical || d.bar0_epoch_stream ||
                    d.grid_y != 1 || d.grid_z != 1 || d.wg_y != 1 || d.wg_z != 1 ||
                    d.bar0_tiles != b::kTiles || d.wg_x != threads || d.grid_x != threads * b::kTiles ||
                    d.kernarg_bytes != (fused ? sizeof(vjwar6::Args) : sizeof a)) return false;
                std::memcpy(&a, d.kernarg, sizeof a);
                if (!sp::ar_v5_supported(a) || a.M != m || a.me != t || a.write_out > 1 || !a.epoch || a.epoch >= limit ||
                    a.epoch != d.bar0_epoch || a.rx != ranks[t].ds41_verify_boundary_rx || a.flag != ranks[t].flag ||
                    (fused && a.write_out) || (ko == k.combine && !a.write_out)) return false;
                if (fused) {
                    vjwar6::Args f{};
                    std::memcpy(&f, d.kernarg, sizeof f);
                    if (!vjwar6::supported(f, m == 1 ? 1 : m <= 4 ? 4 : m <= 6 ? 6 : 12)) return false;
                }
                for (size_t p = 0; p < b::kTp; ++p)
                    if (!a.peer_rx[p] || a.peer_rx[p] != ranks[p].ds41_verify_boundary_rx ||
                        !a.peer_flag[p] || a.peer_flag[p] != ranks[p].flag) return false;
                w = {fused ? Kind::FusedAttention : ko == k.combine ? Kind::Combine :
                     a.write_out ? Kind::Down : Kind::Attention,
                     a.M, a.M * d.bar0_tiles * sp::kI8BlockBytes, d.bar0_tiles, a.epoch};
            } else if (d.bar0_collective && !d.bar0_tropical) {
                // Engram owns separate banks but advances the same flag sequence.
                // No other scalar/descriptor or unknown wire is admissible.
                const auto& km = ranks[t].ds41_verify_k;
                const auto batch = km.find(eg::kBatchSymbol), scalar = km.find("vj_ds41_engram_gather");
                const bool batched = batch != km.end() && ko == batch->second;
                if ((!batched && (scalar == km.end() || ko != scalar->second)) ||
                    d.kernarg_bytes != sizeof(eg::BatchArgs) || d.bar0_epoch_stream) return false;
                eg::BatchArgs g{};
                std::memcpy(&g, d.kernarg, sizeof g);
                const uint32_t rows = batched ? g.M : 1;
                if (g.ar.epoch != d.bar0_epoch || (batched && rows != m) || g.ar.rows != eg::kPitch ||
                    d.bar0_tiles != eg::kTiles) return false;
                w = {batched ? Kind::BatchGather : Kind::Gather, rows, rows * eg::kPitch * 4u, d.bar0_tiles, g.ar.epoch};
            }
            if (!t) first = w;
            else if (!(first == w)) return false;
        }
        if (first.kind != Kind::Other) {
            if (!room(previous, 1) || first.epoch != ++previous) return false;
            if (first.kind == Kind::Gather || first.kind == Kind::BatchGather) continue;
            auto& remaining = first.kind == Kind::Down || first.kind == Kind::Combine ? down : attention;
            if (!remaining) return false;
            --remaining;
        }
    }
    return !attention && !down;
}
} // namespace ds41wire
