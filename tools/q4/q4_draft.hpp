// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "ops/kernels/q4/q4_abi.hpp"
#include "ops/kernels/q4/q4_abi_draft.hpp"

namespace vegajet::q4 {
// Process lifetime: allocations, peer addressing and admission must always agree.
inline const uint32_t draft_rows = [] {
    const char* s = std::getenv("VJ_Q4_MAX_ROWS");
    if (s && !std::strcmp(s, "96")) return 96u;
    if (s && !std::strcmp(s, "64")) return 64u;
    return kMaxBatch;
}();

// Increase scratch without changing the speculative scheduler's row limit.
inline const uint32_t prefill_chunk = [] {
    const char* s = std::getenv("VJ_Q4_PREFILL_CHUNK");
    if (s && !std::strcmp(s, "128")) return kMaxPrefill;
    if (s && !std::strcmp(s, "64")) return 64u;
    return kMaxBatch;
}();
inline const uint32_t scratch_rows = std::max(prefill_chunk, draft_rows);

// Only gathered multi-row draft steps may use the pinned input block. A
// staged single-chat embedding or unknown token retains the ordinary path.
template<class Host, class Batch>
inline bool draft_upload_enabled(const Host& host, const Batch& batch) {
    const char* mode = std::getenv("VJ_Q4_MTP_IQ4");
    if (!mode || std::strcmp(mode,"1") || !host.tok_is_iq4_nl ||
        batch.size() <= kQ4MaxCheck || batch.size() > kDraftSlots) return false;
    for (const auto& t : batch) if (uint32_t(t.token) >= host.vocab) return false;
    return true;
}

template<class Host, class Batch>
inline void pack_draft_upload(uint8_t* dst, const Host& host, const Batch& batch, const uint32_t* ids,
                              const uint32_t* pos, const uint32_t* rows) {
    const size_t n = batch.size();
    std::memcpy(dst, ids, n*4);
    std::memcpy(dst+kDraftSlots*4, pos, n*4);
    std::memcpy(dst+2*kDraftSlots*4, rows, n*4);
    dst += kDraftHeader;
    for (size_t i = 0; i < n; ++i)
        std::memcpy(dst+i*kDraftIQBytes, host.tok_raw.data()+size_t(batch[i].token)*kDraftIQBytes, kDraftIQBytes);
}

// The planner's bit mask and the grouped activation descriptors cover 32 rows.
// Local task indices are relative to the window. Only slot_out survives until reduce.
struct ExpertWindow {
    uint32_t first, count;
    ExpertWindow(uint32_t start, uint32_t rows, uint32_t most = kMaxBatch) : first(start), count(std::min(rows-start, most)) {}
    uint64_t picks(uint64_t base) const { return base + first*kTopK*4u; }
    uint64_t q(uint64_t base) const { return base + first*kD; }
    uint64_t scale(uint64_t base) const { return base + first*(kD/32)*4u; }
    uint64_t gate(uint64_t base) const { return base + first*4u; }
    uint64_t slots(uint64_t base) const { return base + first*9u*kD*4u; }
};

// One expert window for up to 64 rows (Moe8Kernels::wide): a row beyond 32 opens nothing.
inline bool draft_window_wide() { const char* e = std::getenv("VJ_Q4_MOE_WIDE"); return e && std::atoi(e) == 1; }

// 118K, split cache. Fit to mri_long step times, excluding layer 40.
// A planner window cannot reuse another window's expert loads. The trace has
// no router IDs, so estimate distinct IDs by occupancy, not a measured count.
inline double draft_experts(unsigned rows) {
    static const auto occupancy = [] {
        std::array<double, kMaxBatch+1> u{};
        for (unsigned i = 1; i <= kMaxBatch; ++i) u[i] = u[i-1] + (256-u[i-1])*kTopK/256;
        return u;
    }();
    if (rows > kMaxBatch && draft_window_wide()) return 256*(1-std::pow(1-kTopK/256., double(rows)));
    return (rows/kMaxBatch)*occupancy.back() + occupancy[rows%kMaxBatch];
}
// VJ_Q4_DRAFT_COST=2: refit to the row-owner step at 118K (10, 16 and 30 plain rows: 11.9, 13.6, 19.4 ms) and no opening charge.
inline bool draft_cost_now() { const char* e = std::getenv("VJ_Q4_DRAFT_COST"); return e && std::atoi(e) == 2; }
inline double step_ms(unsigned rows, unsigned chats, double experts) {
    if (draft_cost_now()) return 5.0 + .27*rows + .04*experts;
    return 5.1452448 + .4862275*rows + .0357212*chats + .0642368*experts + .9448252*(rows > chats);
}
inline constexpr double draft_row_ms = .0704908;
inline double layer_ms(double rows) { return .3937593 + draft_row_ms*rows; }

// Correct the offline check cost, not the draft-layer cost. The nonlinear
// expert and verify terms remain in the prior: router IDs are not observed.
// Fit centered residuals so a stream of identical shapes learns only a level.
class DraftCostHistory {
    struct Sample { double rows, chats, residual; };
    std::array<Sample,64> history{};
    size_t next = 0, used = 0;
    double row_slope = 0, chat_slope = 0, offset = 0;
public:
    void observe(unsigned rows, unsigned chats, double ms) {
        const double prior = step_ms(rows, chats, draft_experts(rows));
        if (!std::isfinite(ms) || ms < .25*prior || ms > 2*prior) return;
        history[next] = {double(rows), double(chats), ms-prior};
        next = (next+1)%history.size();
        used = std::min(history.size(), used+1);
        Sample mean{};
        for (size_t i = 0; i < used; ++i) {
            mean.rows += history[i].rows;
            mean.chats += history[i].chats;
            mean.residual += history[i].residual;
        }
        const double n = double(used);
        mean.rows /= n, mean.chats /= n, mean.residual /= n;
        // Ridge toward the offline slopes. Equivalent to 4 observations
        // 8 rows / 4 chats away; also keeps the collinear case nonsingular.
        double rr = 256, cc = 64, rc = 0, ry = 0, cy = 0;
        for (size_t i = 0; i < used; ++i) {
            const double r = history[i].rows - mean.rows, c = history[i].chats - mean.chats;
            const double y = history[i].residual - mean.residual;
            rr += r*r, cc += c*c, rc += r*c, ry += r*y, cy += c*y;
        }
        const double det = rr*cc-rc*rc;
        row_slope = std::clamp((ry*cc-cy*rc)/det, -.30, .30);
        chat_slope = std::clamp((cy*rr-ry*rc)/det, -.035, .20);
        offset = mean.residual*n/(n+4) - row_slope*mean.rows - chat_slope*mean.chats;
    }
    double predict(unsigned rows, unsigned chats) const {
        const double prior = step_ms(rows, chats, draft_experts(rows));
        return std::clamp(prior + offset + row_slope*rows + chat_slope*chats, .25*prior, 2*prior);
    }
};

// Use the trunk's balanced Q6 reduction when available. It keeps vocabulary
// visit order (including ties), but publishes 60 partial pairs rather than 64.
// Preload once with VJ_Q4_LOAD_MIX_HEAD; the draft switch is per launch.
template<class Rank>
inline bool draft_head60(Rank& rank, const LmHeadQ6KKA& a) {
    if constexpr (requires { rank.k.mix_head_loaded; }) {
        if (a.M >= 9 && rank.k.mix_head_loaded && std::getenv("VJ_Q4_MTP_HEAD60")) {
            const unsigned tile = a.M == 30 ? 15 : 16;
            rank.q.dispatch(tile == 15 ? rank.k.mix_head15 : rank.k.mix_head16,
                            a, true, 60, (a.M+tile-1)/tile, 1, 1024);
            return true;
        }
    }
    return false;
}

// Historical MTP rows need their raw index keys but have no attention
// consumer. The packed query kernel with zero Q heads handles index-only rows
// (as on the middle scan card). The pool must still see the entire batch.
inline FullPrepKA draft_index_suffix(FullPrepKA a, uint32_t live) {
    a.q_gate = 0;
    a.q_heads = 0;
    a.M -= live;
    a.idx_qk += uint64_t(live)*640u*sizeof(float);
    a.positions += live*sizeof(uint32_t);
    a.seq_ids += live*sizeof(uint32_t);
    return a;
}
template<class Rank>
inline void draft_prep_prefix(Rank& rank, FullPrepKA all, uint32_t live) {
    all.kv_n = rank.w.shard.kv;
    auto prefix = all;
    prefix.M = live;
    const auto suffix = draft_index_suffix(all, live);
    rank.q.dispatch(rank.k.kv_packed, all, true, all.kv_n, all.M, 1, 256);
    rank.q.dispatch(rank.k.query_packed, prefix, false, prefix.q_heads+5u, live, 1, 256);
    rank.q.dispatch(rank.k.query_packed, suffix, false, 5u, suffix.M, 1, 256);
    rank.q.dispatch(rank.k.pool_packed, all, true, all.M, 1, 1, 128);
}

// In the MTP refresh only, gather each pending token first. All rows still
// write their per-position KV and index keys before the pool launch. Only the
// pending rows have consumers after that point. Trunk runs stay contiguous.
template<class Token, class Chats>
unsigned pending_first(std::vector<Token>& batch, std::vector<uint32_t>& hidden, Chats& chats) {
    if (batch.size() == chats.size() || chats.size() < 9) return 0;
    std::vector<Token> ordered(batch.size());
    std::vector<uint32_t> sources(batch.size());
    unsigned next = 0, old = 0, late = unsigned(chats.size());
    for (auto& c : chats) {
        for (; old < c.row; ++old, ++late) {
            ordered[late] = batch[old];
            sources[late] = hidden[old];
        }
        ordered[next] = batch[old];
        sources[next] = hidden[old++];
        c.row = next++;
    }
    batch.swap(ordered);
    hidden.swap(sources);
    return next;
}

// Compare actual useful tokens per ms, not the share of accepted proposals.
// A plain sample still refreshes MTP *after* timing so the trial has a complete
// cache. Once plain wins, never resume from holes in that cache.
struct DraftSpeedGuard {
    unsigned chats = 0, sampled = 0, checks = 0;
    std::array<double,8> plain{};
    double check_ms = 0, tokens = 0, proposal_ms = 0;
    bool retired = false;
    // Patient mode: windows are summed with decay, since six rounds alone
    // vary by several percent and leaving drafts cannot be undone.
    double long_ms = 0, long_tokens = 0;
    unsigned windows = 0;
    // Every fourth plain step writes back the linear state (GDN_DEFER) and
    // costs more, so patient mode averages two whole cycles.
    unsigned plain_steps() const { return patient() ? 8 : 3; }
    static bool patient() {
        const char* s = std::getenv("VJ_Q4_DRAFT_GUARD");
        return s && !std::strcmp(s,"2");
    }

    bool sample(unsigned n) {
        if (retired) return true;
        if (chats != n) { *this = {}; chats = n; }
        return sampled < plain_steps();
    }
    void finish(double ms, unsigned emitted) {
        if (retired || !std::isfinite(ms) || ms <= 0) return;
        if (sampled < plain_steps()) {
            plain[sampled++] = ms;
            if (sampled < plain_steps()) return;
            std::sort(plain.begin(), plain.begin()+sampled);
            if (sampled == 8) { // mean without a stalled step, kept where the median was
                double sum = 0;
                for (double x : plain) sum += std::min(x, 1.5*plain[4]);
                plain[1] = sum/8;
            }
            return;
        }
        const bool slow = patient();
        // One stalled round (host or heat) says nothing about drafts.
        check_ms += slow ? std::min(ms + proposal_ms, 3*plain[1]) : ms + proposal_ms;
        tokens += emitted;
        if (++checks == 6) {
            if (slow) {
                long_ms = .8*long_ms + check_ms;
                long_tokens = .8*long_tokens + tokens;
                const double gain = long_tokens*plain[1]/(chats*long_ms);
                retired = ++windows >= 5 ? gain < 1 : windows >= 2 && gain < .92;
            } else retired = tokens * plain[1] < chats * check_ms;
            if (std::getenv("VJ_Q4_DRAFT_REPORT"))
                std::fprintf(stderr, "DRAFT_GUARD chats=%u plain=%.2f trial=%.2f tok/s %s\n", chats,
                             1000/plain[1], 1000*tokens/(chats*check_ms), retired ? "retire" : "continue");
            checks = 0;
            tokens = check_ms = 0;
        }
    }
};

// Redistribute offers without growing the chosen check. Mode 2 also
// charges the cost of opening an additional expert window.
enum class DraftMid { off, swap, price };
inline DraftMid draft_mid_mode() {
    const char* s = std::getenv("VJ_Q4_DRAFT_MID");
    if (s && !std::strcmp(s,"1")) return DraftMid::swap;
    if (s && !std::strcmp(s,"2")) return DraftMid::price;
    return DraftMid::off;
}
inline bool draft_mid_load(unsigned chats) { return chats >= 20 && chats <= 24; }

// Round 7: at 20 chats 32.1 to 34.3 rows cost 3.49 ms, ~2 ms above
// smooth scaling (2.5 ms at the offline fit's scale). Never a hard cap.
inline double draft_opening(DraftMid mid, unsigned chats, unsigned rows) {
    return mid == DraftMid::price && draft_mid_load(chats) && rows > kMaxBatch && !draft_cost_now() ? 2.5 : 0;
}

// Predict only packet shape, never row contents. On a miss the runtime
// discards the recording before submitting the actual check.
inline unsigned draft_ahead_mode() {
    const char* s = std::getenv("VJ_Q4_DRAFT_AHEAD");
    if (s && !std::strcmp(s,"1")) return 1;
    if (s && !std::strcmp(s,"2")) return 2;
    return 0;
}
inline unsigned draft_ahead_rows(unsigned chats) {
    return chats == 16 ? 30u : draft_mid_load(chats) ? kMaxBatch : 0u;
}

// Bound the prepared check at 16; at mid load keep MID's window price.
inline unsigned draft_balance_width() {
    const char* s = std::getenv("VJ_Q4_DRAFT_BALANCE");
    if (s && !std::strcmp(s,"28")) return 28;
    if (s && !std::strcmp(s,"29")) return 29;
    return s && !std::strcmp(s,"30") ? 30 : 0;
}

struct DraftEstimate {
    std::array<double,3> held{.8,.8,.8};
    double progress = 0; // recent extra tokens; plain rows are equal for all chats
    void see(unsigned d, bool hit) {
        if (d < held.size()) held[d] += .10*(double(hit)-held[d]);
    }
    double chance(unsigned d, double margin_p) const {
        // A low-margin proposal vetoes its entire suffix immediately.
        return margin_p < .50 ? 0 : .65*margin_p + .35*held[d];
    }
};
struct DraftBid {
    unsigned chat, depth;  // 1-based depth, successive bids have decreasing reach
    double reach;
    bool copy;
};
// Price every prefix of the ordered bids, not just the next row. This lets
// several chats amortize the fixed cost of starting another draft step.
inline std::vector<unsigned> draft_plan(std::vector<DraftBid>& bids, unsigned chats, bool mtp, unsigned made = 1,
                                        const DraftCostHistory* costs = nullptr, bool tails = false,
                                        const double* progress = nullptr, DraftMid mid = DraftMid::off,
                                        unsigned recorded = 0, unsigned balance = 0) {
    std::stable_sort(bids.begin(), bids.end(), [](const DraftBid& a, const DraftBid& b) {
        return a.reach != b.reach ? a.reach > b.reach : a.copy > b.copy;
    });
    // With 16 chats, keep the entire check within one 32-row expert window.
    if (!draft_mid_load(chats) || made != 1 || !mtp || !progress) mid = DraftMid::off;
    if (!progress || !mtp || made != 1 || (chats != 16 && mid == DraftMid::off)) balance = 0;
    const bool swap_only = mid != DraftMid::off || balance;
    if (!swap_only && (chats != 16 || made != 1)) progress = nullptr;
    const unsigned limit = balance && chats == 16 ? balance : progress && !swap_only ? kMaxBatch : draft_rows;
    unsigned rows = chats, take = 0;
    double tokens = chats, extra = 0;
    std::array<unsigned,4> count{};
    auto rate = [&](unsigned width, double expected) {
        // Next refresh sees exactly one row per emitted token, including copies.
        const double check = costs ? costs->predict(width, chats) : step_ms(width, chats, draft_experts(width));
        // Layer 40 fit, through KV + index store only: 17.19 us per late row.
        const double refresh = tails ? layer_ms(chats) + .0171947*(expected-chats) : layer_ms(expected);
        const double opening = draft_opening(mid, chats, width);
        // A live fit already observes any saved recording time.
        const double credit = !costs && width == recorded ? .30 : 0;
        return expected / (check + opening + extra + (mtp ? refresh : 0) - credit);
    };
    double best = rate(rows,tokens);
    for (const auto& bid : bids) {
        if (rows == limit) break;
        if (!bid.copy && bid.depth > made) {
            extra += count[bid.depth]++ ? draft_row_ms : layer_ms(1);
        }
        ++rows;
        tokens += bid.reach;
        const double r = rate(rows,tokens);
        if (r > best) best = r, take = rows - chats;
    }
    std::vector<unsigned> depth(chats);
    for (unsigned i = 0; i < take; ++i) ++depth[bids[i].chat];
    if (!progress || extra != 0) return depth;

    // Only reconsider eligible first bids. Never undo a margin veto or open
    // a hole in a copy chain. Bound the total predicted rate loss to 0.5%
    // (1% when balancing longer-term deficits at fixed width).
    double mean = 0;
    for (unsigned i = 0; i < chats; ++i) mean += progress[i];
    mean /= chats;
    rows = chats+take;
    tokens = chats;
    for (unsigned i = 0; i < take; ++i) tokens += bids[i].reach;
    std::vector<DraftBid> waiting;
    for (size_t i = take; i < bids.size(); ++i)
        if (bids[i].depth == 1 && progress[bids[i].chat]+(balance ? 0 : 1) < mean) waiting.push_back(bids[i]);
    std::stable_sort(waiting.begin(), waiting.end(), [&](const DraftBid& a, const DraftBid& b) {
        return progress[a.chat] < progress[b.chat];
    });
    for (const auto& next : waiting) {
        const DraftBid* donor = nullptr;
        // For fixed-width swaps take only the last offer of a chat at or above mean
        // progress. Its mandatory plain row stays; total row count is fixed.
        if (swap_only || rows == limit) {
            for (unsigned i = take; i-- > 0;) {
                const auto& b = bids[i];
                if ((swap_only || (b.copy && b.depth > 1)) && b.depth == depth[b.chat] && progress[b.chat] >= mean) {
                    donor = &b;
                    break;
                }
            }
            if (!donor) break;
        }
        const double expected = tokens + next.reach - (donor ? donor->reach : 0);
        if (rate(rows + !donor, expected) < (balance ? .99 : .995)*best) continue;
        if (donor) --depth[donor->chat]; else ++rows;
        ++depth[next.chat];
        tokens = expected;
    }
    return depth;
}
} // namespace vegajet::q4
