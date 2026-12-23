// SPDX-License-Identifier: AGPL-3.0-only
// CPU TP=3 merge parity for VJ_DS41_MINIMAX_TP3=1 and arena-safe VJ_DS41_MINIMAX_AUTO=1
// (core/ds41_minimax_tp3.hpp, core/ds41_woa_tp3.hpp):
//   * the opt-in toggles are off by default; MINIMAX_TP3 yields the 32-aligned 35/30/35 % shares when armed;
//   * wo_a R=1024 / wo_b K=8192 -> 352 / 320 / 352 rows per group (wo_b K 2816 / 2560 / 2816),
//     k7 MoE expert_ff=2304 -> 800 / 704 / 800, head vocab=129280 -> 45248 / 38784 / 45248;
//   * MINIMAX_AUTO selects an arena-safe skew <= 35/30/35 from the actual per-rank weight bytes for
//     Recipe D stock, Recipe D + DSpark and W4-freed budgets (WOA_W4 / QKV_W4), keeping every rank
//     <= 30.1 GiB (inside the 30.5 GiB arena) and falling back cleanly to equal shares when needed;
//   * the asymmetric shard partials merge bit-exactly (memcmp) to the whole-tensor result for both the
//     fixed minimax and the auto-selected profile.
// The merge parity uses small integer-valued FP32 operands so every intermediate is exactly representable
// and no re-association can change a bit; a mismatch is therefore a real split/merge defect, not rounding.
#include "core/ds41_minimax_tp3.hpp"
#include "core/ds41_woa_tp3.hpp"
#include "core/ds41_woa_w4.hpp"
#include "core/quant_repacker.hpp"
#include "core/sharder.hpp"
#include "core/vm_split_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {
constexpr double kGiB = 1073741824.0;

std::string ranges_str(const std::vector<shard::Range>& r) {
    std::string s;
    for (const auto& x : r) s += (s.empty() ? "" : " ") + std::to_string(x.begin) + "-" + std::to_string(x.end);
    return s;
}
std::vector<uint64_t> sizes_of(const std::vector<shard::Range>& r) {
    std::vector<uint64_t> s;
    for (const auto& x : r) s.push_back(x.size());
    return s;
}
bool covers_exactly(const std::vector<shard::Range>& r, uint64_t n) {
    uint64_t at = 0;
    for (const auto& x : r) {
        if (x.begin != at || x.end < x.begin || x.end > n) return false;
        at = x.end;
    }
    return at == n;
}
bool all_32_aligned(const std::vector<shard::Range>& r) {
    for (const auto& x : r)
        if (x.begin % 32 || x.end % 32) return false;
    return true;
}

// Compact Recipe D (40 layers, 136 routed experts/layer, expert_ff=2304 at the Q3 64-unit K split,
// wo_a groups=8 R=1024, d_model=5120, vocab=129280) budget model mirroring the engine's per-rank
// allocation math. It is used to exercise the arena-safe auto planner across stock / DSpark / W4 cases.
struct RecipeDBudget {
    bool dspark = false;
    bool woa_w4 = false;
    bool qkv_w4 = false;

    std::array<uint64_t, 3> rank_bytes(const std::vector<double>& w) const {
        namespace vs = vegajet::vmsplit;
        blueprint::Description d;
        d.dims.d_model = 5120;
        d.dims.expert_ff = 2304;
        d.dims.n_q_heads = 64;
        d.dims.n_kv_heads = 1;
        d.dims.head_dim = 512;
        d.mixer.assign(1, blueprint::Mixer::Mla);
        vs::Context c;
        c.dims = &d.dims;
        c.desc = &d;
        c.tp = 3;
        c.weights = w;
        c.ff_unit = 64;  // Q3_DOT8 down projection native K unit
        c.attn_out_block = 32;
        c.woa_groups = 8;
        c.woa_R = 1024;
        const auto up = vs::split_for(c, "blk.0.ffn_gate_exps.weight", 2304, 5120, false);
        const auto head = shard::split_rows(129280, w, shard::kRowUnit);
        std::array<uint64_t, 3> out{0, 0, 0};
        for (uint32_t rk = 0; rk < 3; ++rk) {
            // Routed experts: 40 layers x 136 experts x (gate, up, down), Q3_DOT8 at this rank's FF slice.
            const uint64_t ff = up.ranges[rk].size();
            const uint64_t q3 = quant::VramBudgetPlanner::estimate_bytes(
                quant::NativeFormat::VJ_Q3_DOT8, quant::DiskQuantType::F32, ff, 5120, 1);
            const uint64_t routed = 40ull * 136ull * 3ull * q3;
            // Shared experts follow the same FF split; calibrated to the measured 0.247 GiB/rank at 768 rows.
            const double shared = 0.247 * kGiB * (double(ff) / 768.0);
            // Grouped wo_a strips and matching wo_b K columns.
            const auto span = woa_tp3::r_slice_weighted(1024, 3, rk, w);
            const uint64_t rows_a = 8ull * span.size();
            const uint64_t wo_a_layer =
                woa_w4 ? woa_w4::image_bytes(1, rows_a, 4096)
                       : rows_a * 4096ull + ((rows_a + 31ull) / 32ull) * (4096ull / 32ull);
            const uint64_t wo_a = 40ull * wo_a_layer;
            const uint64_t wo_b_layer = 5120ull * (rows_a / 2ull) + 5120ull * (rows_a / 32ull) * 2ull;
            const uint64_t wo_b = 40ull * wo_b_layer;
            // Sharded LM head (Q4_DOT8, 5120 columns).
            const uint64_t head_b = head[rk].size() * (5120ull / 2ull) + head[rk].size() * (5120ull / 32ull) * 2ull;
            // Replicated / fixed weights: engram 0.311, hc 0.147, other 0.125, wq_b 0.901, wq_a+wkv 0.364.
            double fixed = 1.848 * kGiB;
            if (dspark) fixed += 0.864 * kGiB;  // 3 MTP blocks, measured 0.864 GiB/rank
            if (qkv_w4) {
                // wq_a (1280x5120) + wkv (512x5120), 40 layers, each halved to VJ_Q4_DOT8.
                fixed -= double(ds41_minimax_tp3::qkv_w4_saved_bytes(1280, 5120) +
                                ds41_minimax_tp3::qkv_w4_saved_bytes(512, 5120)) * 40.0;
            }
            out[rk] = static_cast<uint64_t>(fixed + double(routed) + shared + double(wo_a + wo_b + head_b));
        }
        return out;
    }
};
}  // namespace

int main() {
    // ---- env toggle: default off, truthy values arm the 35/30/35 profile --------------------------------
    ::unsetenv("VJ_DS41_MINIMAX_TP3");
    CHECK(!ds41_minimax_tp3::env_on());
    ::setenv("VJ_DS41_MINIMAX_TP3", "0", 1);
    CHECK(!ds41_minimax_tp3::env_on());
    ::setenv("VJ_DS41_MINIMAX_TP3", "1", 1);
    CHECK(ds41_minimax_tp3::env_on());
    const std::vector<double> w = ds41_minimax_tp3::weights(3);
    CHECK(w.size() == 3 && std::fabs(w[0] - 0.35) < 1e-12 && std::fabs(w[1] - 0.30) < 1e-12 &&
          std::fabs(w[2] - 0.35) < 1e-12);
    CHECK(ds41_minimax_tp3::weights(2).empty() && ds41_minimax_tp3::weights(4).empty());

    // ---- auto toggle: default off, truthy arms it; skew parametrisation stays within [equal, 35/30/35] ----
    ::unsetenv("VJ_DS41_MINIMAX_AUTO");
    CHECK(!ds41_minimax_tp3::auto_env_on());
    ::setenv("VJ_DS41_MINIMAX_AUTO", "0", 1);
    CHECK(!ds41_minimax_tp3::auto_env_on());
    ::setenv("VJ_DS41_MINIMAX_AUTO", "1", 1);
    CHECK(ds41_minimax_tp3::auto_env_on());
    {
        const auto eq = ds41_minimax_tp3::equal_weights(3);
        const auto mid = ds41_minimax_tp3::skew_weights(0.5);
        const auto hi = ds41_minimax_tp3::skew_weights(1.0);
        CHECK(std::fabs(eq[0] - 1.0 / 3.0) < 1e-12 && std::fabs(eq[1] - 1.0 / 3.0) < 1e-12);
        CHECK(std::fabs(mid[0] + mid[2] + mid[1] - 1.0) < 1e-12 && mid[0] > 1.0 / 3.0 && mid[1] < 1.0 / 3.0);
        CHECK(std::fabs(hi[0] - 0.35) < 1e-12 && std::fabs(hi[1] - 0.30) < 1e-12 && std::fabs(hi[2] - 0.35) < 1e-12);
        CHECK(ds41_minimax_tp3::qkv_w4_saved_bytes(1280, 5120) == 1280ull * 2560ull);
    }

    // ---- wo_a R=1024 / wo_b K=8192: 352 / 320 / 352 rows (11 / 10 / 11 units of 32) -------------------
    {
        const uint64_t R = 1024, groups = 8;
        const std::vector<uint64_t> want_rows = {352, 320, 352};
        uint64_t rows_cover = 0, cols_cover = 0;
        for (uint32_t rk = 0; rk < 3; ++rk) {
            const auto s = woa_tp3::r_slice_weighted(R, 3, rk, w);
            CHECK(s.size() == want_rows[rk]);
            CHECK(s.begin % 32 == 0 && s.end % 32 == 0);
            const auto st = woa_tp3::strips_weighted(groups, R, 3, rk, w);
            CHECK(st.size() == groups);
            uint64_t cols = 0;
            for (const auto& sp : st) {
                CHECK(sp.begin % 32 == 0 && sp.end % 32 == 0);
                CHECK(sp.end - sp.begin == want_rows[rk]);
                cols += sp.size();
            }
            CHECK(cols == groups * want_rows[rk]);  // wo_b's this-rank K columns
            rows_cover += s.size();
            cols_cover += cols;
            std::printf("wo_a rank %u: R [%llu, %llu) = %llu rows, %u groups -> wo_b K %llu cols\n", rk,
                        (unsigned long long)s.begin, (unsigned long long)s.end, (unsigned long long)s.size(),
                        (unsigned)(groups), (unsigned long long)cols);
        }
        CHECK(rows_cover == R && cols_cover == groups * R);
        CHECK(woa_tp3::eligible(groups, R, 3, w));
        // Every strip boundary indexes the same 32-row scale blocks / K units: the strips partition both axes.
        std::vector<int> hit(groups * R, 0);
        for (uint32_t rk = 0; rk < 3; ++rk)
            for (const auto& sp : woa_tp3::strips_weighted(groups, R, 3, rk, w))
                for (uint64_t i = sp.begin; i < sp.end; ++i) ++hit[i];
        CHECK(std::all_of(hit.begin(), hit.end(), [](int c) { return c == 1; }));
        // malformed weights fail closed
        CHECK(woa_tp3::r_slice_weighted(R, 3, 0, {0.35, 0.0, 0.65}).size() == 0);
        CHECK(woa_tp3::r_slice_weighted(R, 3, 0, {0.5, 0.5}).size() == 0);
    }

    // ---- k7_moe expert_ff=2304 and head vocab=129280 splits through the real policy --------------------
    namespace vs = vegajet::vmsplit;
    vegajet::blueprint::Description d;
    d.dims.d_model = 5120;
    d.dims.expert_ff = 2304;
    d.dims.n_q_heads = 64;
    d.dims.n_kv_heads = 1;
    d.dims.head_dim = 512;
    d.mixer.assign(1, vegajet::blueprint::Mixer::Mla);
    vs::Context c;
    c.dims = &d.dims;
    c.desc = &d;
    c.tp = 3;
    c.weights = w;
    c.ff_unit = 32;
    c.attn_out_block = 32;
    {
        const auto up = vs::split_for(c, "blk.0.ffn_gate_exps.weight", 2304, 5120, false);
        const auto up2 = vs::split_for(c, "blk.0.ffn_up_exps.weight", 2304, 5120, false);
        const auto dn = vs::split_for(c, "blk.0.ffn_down_exps.weight", 5120, 2304, false);
        CHECK(up.mode == vs::Mode::Rows && !up.gap);
        CHECK(up2.mode == vs::Mode::Rows && up2.ranges.size() == 3);
        CHECK(dn.mode == vs::Mode::Cols && dn.ranges.size() == 3);
        const std::vector<uint64_t> want = {800, 704, 800};
        CHECK(sizes_of(up.ranges) == want);
        CHECK(sizes_of(up2.ranges) == want);
        CHECK(sizes_of(dn.ranges) == want);
        CHECK(covers_exactly(up.ranges, 2304) && covers_exactly(dn.ranges, 2304));
        CHECK(all_32_aligned(up.ranges) && all_32_aligned(dn.ranges));
        std::printf("k7_moe expert_ff=2304 -> gate/up rows and down K cols: %s\n", ranges_str(up.ranges).c_str());
    }
    {
        const auto head = shard::split_rows(129280, w, shard::kRowUnit);
        const std::vector<uint64_t> want = {45248, 38784, 45248};
        CHECK(sizes_of(head) == want);
        CHECK(covers_exactly(head, 129280));
        CHECK(all_32_aligned(head));
        std::printf("head.weight 129280 rows -> %s\n", ranges_str(head).c_str());
    }

    // ---- VJ_DS41_MINIMAX_AUTO=1: arena-safe skew across Recipe D stock / DSpark / W4-freed budgets ------
    std::vector<double> auto_w;
    {
        const uint64_t overhead = 28ull << 20;  // non-weight ctx=256 state/scratch reserve used by the engine
        const uint64_t cap = ds41_minimax_tp3::safe_cap_bytes() - overhead;
        const std::array<uint64_t, 3> caps{cap, cap, cap};
        const auto check_case = [&](const char* tag, const RecipeDBudget& model, bool want_skew) {
            const auto plan = ds41_minimax_tp3::plan_auto(
                caps, [&](const std::vector<double>& cand, uint64_t used[3]) {
                    const auto rb = model.rank_bytes(cand);
                    for (uint32_t rk = 0; rk < 3; ++rk) used[rk] = rb[rk];
                });
            CHECK(plan.weights.size() == 3);
            CHECK(plan.feasible && !plan.fallback_equal);
            for (uint32_t rk = 0; rk < 3; ++rk) {
                CHECK(plan.weights[rk] > 0.0);
                CHECK(plan.weights[rk] <= 0.35 + 1e-12);
            }
            CHECK(std::fabs(plan.weights[0] + plan.weights[1] + plan.weights[2] - 1.0) < 1e-12);
            CHECK(plan.weights[0] >= 1.0 / 3.0 - 1e-12 && plan.weights[2] >= 1.0 / 3.0 - 1e-12);
            CHECK(plan.weights[1] <= 1.0 / 3.0 + 1e-12);
            if (want_skew) CHECK(plan.skew > 0.0 && plan.weights[1] < 1.0 / 3.0 - 1e-9);
            const auto rb = model.rank_bytes(plan.weights);
            for (uint32_t rk = 0; rk < 3; ++rk) {
                CHECK(rb[rk] <= cap);
                CHECK(double(rb[rk] + overhead) <= ds41_minimax_tp3::safe_cap_bytes());
                CHECK(double(rb[rk] + overhead) <= 30.1 * kGiB);
            }
            std::printf("AUTO %-22s -> r0=%.2f%% r1=%.2f%% r2=%.2f%% skew=%.4f | weights %.3f / %.3f / %.3f GiB (+%.3f GiB overhead <= 30.1)\n",
                        tag, plan.weights[0] * 100.0, plan.weights[1] * 100.0, plan.weights[2] * 100.0, plan.skew,
                        double(rb[0]) / kGiB, double(rb[1]) / kGiB, double(rb[2]) / kGiB, double(overhead) / kGiB);
            return plan;
        };
        const auto stock = check_case("stock", RecipeDBudget{}, true);
        auto_w = stock.weights;
        check_case("stock+dspark", RecipeDBudget{true, false, false}, true);
        check_case("stock+woa_w4", RecipeDBudget{false, true, false}, true);
        check_case("stock+dspark+woa_w4", RecipeDBudget{true, true, false}, true);
        check_case("stock+qkv_w4", RecipeDBudget{false, false, true}, true);
        check_case("stock+dspark+both_w4", RecipeDBudget{true, true, true}, true);
        // W4-freed budget is strictly smaller than stock at equal shares.
        const auto eq = ds41_minimax_tp3::equal_weights(3);
        const auto eq_stock = RecipeDBudget{false, false, false}.rank_bytes(eq);
        const auto eq_w4 = RecipeDBudget{false, true, true}.rank_bytes(eq);
        for (uint32_t rk = 0; rk < 3; ++rk) CHECK(eq_w4[rk] < eq_stock[rk]);
        // Per-rank caps equal to the equal split's exact bytes leave no skew room (any skew raises rank 2):
        // the planner must stay on equal 33.3/33.3/33.3%.
        const std::array<uint64_t, 3> tight{eq_stock[0], eq_stock[1], eq_stock[2]};
        const auto no_skew = ds41_minimax_tp3::plan_auto(
            tight, [&](const std::vector<double>& cand, uint64_t used[3]) {
                const auto rb = RecipeDBudget{false, false, false}.rank_bytes(cand);
                for (uint32_t rk = 0; rk < 3; ++rk) used[rk] = rb[rk];
            });
        CHECK(no_skew.feasible && no_skew.skew == 0.0 && std::fabs(no_skew.weights[1] - 1.0 / 3.0) < 1e-12);
        // A budget below even the equal baseline falls back cleanly to 33.3/33.3/33.3%, never larger.
        uint64_t eq_max = std::max({eq_stock[0], eq_stock[1], eq_stock[2]});
        const std::array<uint64_t, 3> impossible{eq_max - 1u, eq_max - 1u, eq_max - 1u};
        const auto fallback = ds41_minimax_tp3::plan_auto(
            impossible, [&](const std::vector<double>& cand, uint64_t used[3]) {
                const auto rb = RecipeDBudget{false, false, false}.rank_bytes(cand);
                for (uint32_t rk = 0; rk < 3; ++rk) used[rk] = rb[rk];
            });
        CHECK(!fallback.feasible && fallback.fallback_equal && fallback.skew == 0.0);
        CHECK(fallback.weights.size() == 3 && std::fabs(fallback.weights[0] - 1.0 / 3.0) < 1e-12);
    }

    // ---- CPU merge parity: asymmetric partial sums bit-exact with the whole-tensor result ----------------
    // Values are small integers in FP32: every product and partial sum is exactly representable, so a
    // rank-ordered merge must byte-match the whole reduction rather than merely land within an epsilon.
    const std::vector<std::pair<std::string, std::vector<double>>> profiles = {
        {"fixed 35/30/35", w},
        {"auto", auto_w},
    };
    for (const auto& [tag, wsel] : profiles) {
        {
            // wo_a / wo_b: rank r owns R strip rows [lo, hi); it computes z_r = A[lo:hi] * x and y_r = B[:, lo:hi] * z_r.
            const uint64_t R = 1024, K = 9, N = 11;
            std::vector<float> A(size_t(R) * K), B(size_t(N) * R), x(K);
            for (size_t i = 0; i < A.size(); ++i) A[i] = float(int((i * 7 + 3) % 5) - 2);
            for (size_t i = 0; i < B.size(); ++i) B[i] = float(int((i * 11 + 5) % 3) - 1);
            for (size_t i = 0; i < K; ++i) x[i] = float(int((i * 5 + 1) % 3) - 1);
            std::vector<float> ref(N, 0.0f);
            for (uint64_t r = 0; r < R; ++r) {
                volatile float z = 0.0f;
                for (uint64_t k = 0; k < K; ++k) { volatile float p = A[size_t(r) * K + k] * x[k]; z = z + p; }
                for (uint64_t n = 0; n < N; ++n) { volatile float p = B[size_t(n) * R + r] * z; ref[n] = ref[n] + p; }
            }
            std::vector<float> merged(N, 0.0f);
            for (uint32_t rk = 0; rk < 3; ++rk) {
                const auto s = woa_tp3::r_slice_weighted(R, 3, rk, wsel);
                std::vector<float> z(s.size());
                for (uint64_t i = 0; i < s.size(); ++i) {
                    volatile float a = 0.0f;
                    for (uint64_t k = 0; k < K; ++k) {
                        volatile float p = A[size_t(s.begin + i) * K + k] * x[k];
                        a = a + p;
                    }
                    z[i] = a;
                }
                for (uint64_t n = 0; n < N; ++n) {
                    volatile float part = 0.0f;
                    for (uint64_t i = 0; i < s.size(); ++i) {
                        volatile float p = B[size_t(n) * R + s.begin + i] * z[i];
                        part = part + p;
                    }
                    merged[n] = merged[n] + part;  // ArTile rank-ordered merge
                }
            }
            CHECK(std::memcmp(ref.data(), merged.data(), ref.size() * sizeof(float)) == 0);
            std::printf("wo_a/wo_b %s merge: bit-exact (%zu floats)\n", tag.c_str(), ref.size());
        }
        {
            // k7 MoE down projection: rank r sums its FF row/K-column shard, then one AllReduce merges in rank order.
            vs::Context cw = c;
            cw.weights = wsel;
            const uint64_t FF = 2304, D = 7;
            std::vector<float> W(size_t(D) * FF), x(FF);
            for (size_t i = 0; i < W.size(); ++i) W[i] = float(int((i * 13 + 7) % 3) - 1);
            for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 3 + 1) % 5) - 2);
            std::vector<float> ref(D, 0.0f);
            for (uint64_t k = 0; k < FF; ++k)
                for (uint64_t d = 0; d < D; ++d) { volatile float p = W[size_t(d) * FF + k] * x[k]; ref[d] = ref[d] + p; }
            const auto ranges = vs::split_for(cw, "blk.0.ffn_down_exps.weight", 5120, 2304, false).ranges;
            CHECK(ranges.size() == 3);
            std::vector<float> merged(D, 0.0f);
            for (uint32_t rk = 0; rk < ranges.size(); ++rk) {
                std::vector<float> part(D, 0.0f);
                for (uint64_t k = ranges[rk].begin; k < ranges[rk].end; ++k)
                    for (uint64_t d = 0; d < D; ++d) { volatile float p = W[size_t(d) * FF + k] * x[k]; part[d] = part[d] + p; }
                for (uint64_t d = 0; d < D; ++d) merged[d] = merged[d] + part[d];
            }
            CHECK(std::memcmp(ref.data(), merged.data(), ref.size() * sizeof(float)) == 0);
            std::printf("k7_moe %s merge (%s): bit-exact (%zu floats)\n", tag.c_str(), ranges_str(ranges).c_str(), ref.size());
        }
        {
            // head.weight rows: shards partition the vocabulary exactly; local argmax merges (max, tie -> lower row)
            // to the same token as the whole head.
            const uint64_t V = 129280;
            const auto head = shard::split_rows(V, wsel, shard::kRowUnit);
            CHECK(covers_exactly(head, V));
            std::vector<float> logits(V);
            for (uint64_t i = 0; i < V; ++i) logits[i] = float(int((i * 17 + 9) % 23) - 11);
            auto whole_arg = [&]() {
                uint64_t best = 0;
                for (uint64_t i = 1; i < V; ++i)
                    if (logits[i] > logits[best]) best = i;
                return best;
            }();
            std::vector<uint64_t> local;
            for (const auto& rg : head) {
                uint64_t best = rg.begin;
                for (uint64_t i = rg.begin + 1; i < rg.end; ++i)
                    if (logits[i] > logits[best]) best = i;
                local.push_back(best);
            }
            uint64_t merged_arg = local[0];
            for (size_t i = 1; i < local.size(); ++i) {
                const uint64_t a = local[i], b = merged_arg;
                if (logits[a] > logits[b] || (logits[a] == logits[b] && a < b)) merged_arg = a;
            }
            CHECK(merged_arg == whole_arg);
            for (size_t rk = 0; rk < head.size(); ++rk)
                CHECK(local[rk] >= head[rk].begin && local[rk] < head[rk].end);
            std::printf("head %s argmax merge: exact (token %llu)\n", tag.c_str(), (unsigned long long)merged_arg);
        }
    }

    std::printf(fails ? "test_ds41_minimax_tp3 FAIL\n" : "test_ds41_minimax_tp3 PASS\n");
    return fails ? 1 : 0;
}
