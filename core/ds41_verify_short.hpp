// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_verify_combine_rq.hpp"
#include <cstdlib>
#include <cstring>

namespace vjshort {
// Match only the plain, prequantized exact-width W4A8 producer and the
// validated micro row packet(s). Nothing is reordered across the pair.
inline constexpr const char* m2_sol = "vj_ds41_verify_m2_sol";
inline constexpr const char* trunk[] = {"vj_ds41_verify_trunk_sol4", "vj_ds41_verify_trunk_sol",
                                        "vj_ds41_verify_trunk_sol12"};
inline bool trunk_on() {
    const auto* v = std::getenv("VJ_DS41_VERIFY_TRUNK_SOL");
    return v && !std::strcmp(v, "1");
}
inline const char* trunk_symbol(unsigned M) { return trunk[M > 6 ? 2 : M > 4]; }

template<class Dispatch, class Rank, bool Sol = false, bool Trunk = false, bool SourceOnly = false>
bool match(const Dispatch& d, const Dispatch& next, const Rank& rank, unsigned M, Args& f) {
    auto get = [&](const char* name) -> uint64_t {
        auto i = rank.ds41_verify_k.find(name);
        return i == rank.ds41_verify_k.end() ? 0 : i->second;
    };
    static_assert(!SourceOnly || Trunk);
    if constexpr (!SourceOnly) if (!rank.ds41_verify_arrivals) return false;
    vjwar6::Kernels k{};
    if constexpr (Trunk) {
        if (M < 2 || M > 12 || (!SourceOnly && !get(trunk_symbol(M)))) return false;
        constexpr unsigned fmt = vjdensev3::kW4A8;
        k.dense = get(M > 6 ? vjburst::dense[fmt] : vjsol::dense[M > 4][fmt]);
        if (M == 2 && d.kernel_object == get(vjsol::dense_m2[fmt])) k.dense = d.kernel_object;
        if (M == 3 && d.kernel_object == get(vjultra::dense3[fmt])) k.dense = d.kernel_object;
    } else {
        if (M < 1 || M > 2 || !get(Sol ? m2_sol : rms[M-1])) return false;
        k.dense = get((M == 1 ? vjsol::dense_m1 : vjsol::dense_m2)[vjdensev3::kW4A8]);
    }
    auto& a = f.dense;
    if (!d.barrier || !vjwar6::dense_wob(d, k, &a) || a.M != M || a.flags || !a.cols || a.cols % 1024 ||
        a.format != vjdensev3::kW4A8 || !a.rows_a || !a.x || !a.xs || !a.y_a) return false;
    if (!next.barrier || !next.kernel_object || next.system_collective || next.bar0_collective || next.bar0_tropical ||
        next.kernarg_bytes != sizeof(f.rms) || next.wg_x != 256 || next.wg_y != 1 || next.wg_z != 1 ||
        next.grid_y != M || next.grid_z != 1 ||
        !((next.kernel_object == get(vjmicro::kRmsSymbol) && next.grid_x == 256 * vjmicro::kRmsWorkgroups) ||
          (next.kernel_object == get(vjflat::rms) && next.grid_x == 256 * vjflat::rms_groups))) return false;
    std::memcpy(&f.rms, next.kernarg, sizeof f.rms);
    if (!f.rms.rows[0].base.cols) return false;
    for (const auto& r : f.rms.rows) {
        if (!r.base.cols) continue;
        if (!(r.base.x == a.y_a && r.base.cols == a.rows_a && r.x == a.y_a_tok_bytes) &&
            !(r.base.x == a.y_b && r.base.cols == a.rows_b && r.x == a.y_b_tok_bytes)) return false;
    }
    if constexpr (Trunk) {
        // Both views have passed pack_micro_rows. Require the exact attention
        // pair, never a single indexer row or a raw-FP32 staging prologue.
        const auto& q = f.rms.rows[0].base;
        const auto& kv = f.rms.rows[1].base;
        if (a.cols != 5120 || a.rows_a != 1280 || a.rows_b != 512 || !vjdensev3::dual_compatible(a, 12) ||
            !a.w_a || !a.ws_a || !a.w_b || !a.ws_b || !a.y_b || a.y_a == a.y_b ||
            q.x != a.y_a || kv.x != a.y_b || q.cols != a.rows_a || kv.cols != a.rows_b ||
            !q.w || !kv.w || !q.q || !q.sc || !kv.out || q.mode > 1 || kv.mode != 2) return false;
    }
    if constexpr (Sol) {
        // Both views have already passed pack_micro_rows. The final six
        // waves split 2+2+1+1 over the two rows and two tokens.
        const auto& x = f.rms.rows[0].base;
        const auto& y = f.rms.rows[1].base;
        if (M != 2 || a.cols != 5120 || !a.rows_b || a.rows_a > 8192 || a.rows_b > 8192 ||
            !a.w_a || !a.w_b || !a.ws_a || !a.ws_b || !a.y_b || !y.cols || x.x == y.x ||
            a.x_tok_bytes < 5120 || a.xs_tok_bytes < 640 || (a.x | a.x_tok_bytes) % 8 ||
            a.y_a_tok_bytes < 4*a.rows_a || a.y_b_tok_bytes < 4*a.rows_b ||
            (a.y_a_tok_bytes | a.y_b_tok_bytes) % 4) return false;
    }
    if constexpr (!SourceOnly) f.counter = rank.ds41_verify_arrivals + offset;
    return true;
}
template<class Dispatch, class Rank, class Patch>
unsigned fold(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
              std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts, unsigned M) {
    if (M < 1 || M > 2) return 0;
    return vjrq::fold_pairs<Args>(ds, ranks, patches, cuts, M, match<Dispatch,Rank>, rms[M-1], false);
}
template<class Dispatch, class Rank, class Patch>
unsigned fold_sol(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
                  std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts, unsigned M) {
    if (M != 2) return 0;
    return vjrq::fold_pairs<Args>(ds, ranks, patches, cuts, M, match<Dispatch,Rank,true>, m2_sol, false, 384);
}
template<class Dispatch, class Rank, class Patch>
unsigned fold_trunk(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
                    std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts, unsigned M) {
    if (M < 2 || M > 12) return 0;
    return vjrq::fold_pairs<Args,12>(ds, ranks, patches, cuts, M, match<Dispatch,Rank,false,true>, trunk_symbol(M), false);
}
} // namespace vjshort
