// SPDX-License-Identifier: AGPL-3.0-only
// Tropical (max, +) semiring reduce over the 8-byte (max_val, global_vocab_idx) ArgmaxPair wire ABI that
// Opcode::ReduceArgmax publishes into every peer's BAR0 mailbox (ops/kernels/vj_universal_vm.hip,
// reduce_argmax_op, plus the CPU reference in core/vm_interp.cpp). Each rank folds only its own logits
// slice, so the result also depends on the order the peers complete in: the combinator has to be a strict
// weak order over (value, global index), not "compare values and hope".
#include "core/sharder.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using vegajet::shard::Range;
using vegajet::vm::ArgmaxPair;

namespace {

// The wire record is float + uint32_t: 8 bytes, 8-byte aligned, no padding, nothing wider than the two fields
// the peers exchange. A (float, float) layout or a padded record would silently corrupt a peer's reduce.
static_assert(sizeof(ArgmaxPair) == 8 && alignof(ArgmaxPair) == 8, "ArgmaxPair is an 8-byte mailbox word");
static_assert(offsetof(ArgmaxPair, max_val) == 0 && offsetof(ArgmaxPair, global_vocab_idx) == 4,
              "ArgmaxPair wire offsets");
static_assert(std::is_standard_layout<ArgmaxPair>::value && std::is_trivially_copyable<ArgmaxPair>::value,
              "ArgmaxPair must be memcpy-able across the mailbox");

constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr uint32_t kRanks = 3;
constexpr uint32_t kRows = 248320;  // LM-head logits of the TP=3 reference geometry

// (z_a, idx_a) (+) (z_b, idx_b) = the pair with the larger z; on exact equality of z the SMALLER global index.
//
// Only quiet ordered compares on floats are used - `>` then `==`. gfx906 evaluates V_CMP_GT_F32 / V_CMP_EQ_F32
// with the same IEEE-754 meaning as x86-64's ucomiss (both false when an operand is NaN), no FMA, no fast-math
// contract and no x87 excess precision is involved on either side, so the predicate is bit-for-bit the same on
// host and device. Signed zeros compare equal, so +0.0 and -0.0 fall through to the index tie-break exactly
// like any other equal logit; nothing inspects a sign bit or a NaN payload.
//
// A pair whose value is NaN loses to every number (both compares are false against it). Two NaNs are ordered
// by index instead, because that keeps the operator a strict weak order - hence associative and commutative -
// even for a rank that produced nothing but NaNs, which is what makes the fold order-independent.
bool wins(const ArgmaxPair& a, const ArgmaxPair& b) {
    const bool a_nan = std::isnan(a.max_val), b_nan = std::isnan(b.max_val);
    if (a_nan || b_nan) return a_nan != b_nan ? b_nan : a.global_vocab_idx < b.global_vocab_idx;
    return a.max_val > b.max_val || (a.max_val == b.max_val && a.global_vocab_idx < b.global_vocab_idx);
}

// reduce_argmax_op()'s literal predicate: the two ordered compares, no NaN branch. On every input holding at
// least one number it must select the same pair as wins(), which is checked below.
bool wins_ieee(const ArgmaxPair& a, const ArgmaxPair& b) {
    return a.max_val > b.max_val || (a.max_val == b.max_val && a.global_vocab_idx < b.global_vocab_idx);
}

// Negative control: the same reduce with the tie-break flipped to the LARGEST index. If a case below cannot
// tell this apart from wins(), the tie-break is not actually tested.
bool wins_largest_idx(const ArgmaxPair& a, const ArgmaxPair& b) {
    return a.max_val > b.max_val || (a.max_val == b.max_val && a.global_vocab_idx > b.global_vocab_idx);
}

template <typename Win>
ArgmaxPair fold(const std::vector<ArgmaxPair>& v, const std::vector<size_t>& order, Win win) {
    VJ_CHECK(!order.empty() && order.size() == v.size());
    ArgmaxPair acc = v[order[0]];
    for (size_t k = 1; k < order.size(); ++k)
        if (win(v[order[k]], acc)) acc = v[order[k]];
    return acc;
}

// Balanced pairwise tree: the shape a warp-shuffle or BAR0 tree reduction takes, where the two operands of a
// step come from different ranks.
template <typename Win>
ArgmaxPair tree(std::vector<ArgmaxPair> v, Win win) {
    VJ_CHECK(!v.empty());
    while (v.size() > 1) {
        std::vector<ArgmaxPair> next;
        next.reserve((v.size() + 1) / 2);
        for (size_t i = 0; i + 1 < v.size(); i += 2) next.push_back(win(v[i + 1], v[i]) ? v[i + 1] : v[i]);
        if (v.size() % 2) next.push_back(v.back());
        v.swap(next);
    }
    return v.front();
}

// One rank's local argmax, exactly as reduce_argmax_op() computes it: `logits` is this rank's slice and every
// index it reports is global (row_offset + local row). The seed is the reduce identity carrying the rank's
// smallest index, so a rank whose logits are all -inf still reports its own first row.
ArgmaxPair local_pair(const float* logits, uint32_t rows, uint32_t row_offset) {
    ArgmaxPair best{kNegInf, row_offset};
    for (uint32_t i = 0; i < rows; ++i) {
        const ArgmaxPair c{logits[i], row_offset + i};
        if (wins(c, best)) best = c;
    }
    return best;
}

// The same fold over an explicit candidate list: a rank whose every other row is -inf cannot beat the seed that
// already carries its smallest index, so the sweeps fold the drawn rows instead of the whole 86 k-row slice.
ArgmaxPair local_pair_of(const std::vector<ArgmaxPair>& cands, uint32_t row_offset) {
    ArgmaxPair best{kNegInf, row_offset};
    for (const ArgmaxPair& c : cands)
        if (wins(c, best)) best = c;
    return best;
}

std::vector<ArgmaxPair> rank_pairs(const std::vector<float>& logits, const std::vector<Range>& parts) {
    std::vector<ArgmaxPair> out;
    out.reserve(parts.size());
    for (const Range& r : parts)
        out.push_back(local_pair(&logits[static_cast<size_t>(r.begin)], static_cast<uint32_t>(r.size()),
                                 static_cast<uint32_t>(r.begin)));
    return out;
}

// The published mailbox: peer_pair[c] is an [2][n] bank of 8-byte records and the epoch selects bank
// (epoch & 1), so consecutive tokens never mix. Publishes and reads go through the raw bytes, which is what
// crosses PCIe.
struct Mailbox {
    alignas(8) uint8_t record[2][kRanks][sizeof(ArgmaxPair)];
};

void publish(Mailbox& mb, uint32_t epoch, const std::vector<ArgmaxPair>& pairs) {
    VJ_CHECK(pairs.size() == kRanks);
    for (uint32_t r = 0; r < kRanks; ++r)
        std::memcpy(mb.record[epoch & 1u][r], &pairs[r], sizeof(ArgmaxPair));
}

std::vector<ArgmaxPair> receive(const Mailbox& mb, uint32_t epoch) {
    std::vector<ArgmaxPair> out(kRanks);
    for (uint32_t r = 0; r < kRanks; ++r) std::memcpy(&out[r], mb.record[epoch & 1u][r], sizeof(ArgmaxPair));
    return out;
}

// Every reduce order the peers can execute in: rank order, reverse, balanced tree, and three shuffles. Each
// yields one (value, index) pair and all of them must be identical bit for bit.
std::vector<ArgmaxPair> reduce_orders(const std::vector<ArgmaxPair>& pairs, uint32_t seed = 0x5EEDu) {
    std::vector<size_t> order(pairs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::vector<ArgmaxPair> out;
    out.push_back(fold(pairs, order, wins));
    std::reverse(order.begin(), order.end());
    out.push_back(fold(pairs, order, wins));
    out.push_back(tree(pairs, wins));
    std::mt19937 rng(seed);
    for (int k = 0; k < 3; ++k) {
        std::shuffle(order.begin(), order.end(), rng);
        out.push_back(fold(pairs, order, wins));
    }
    return out;
}

// The case's expected winner, checked in every fold order and bit for bit against the other orders.
void expect_winner(const std::vector<ArgmaxPair>& pairs, uint32_t idx, float val) {
    const auto outs = reduce_orders(pairs);
    for (const ArgmaxPair& o : outs) {
        VJ_CHECK(std::memcmp(&o, &outs.front(), sizeof(ArgmaxPair)) == 0);
        VJ_CHECK(o.global_vocab_idx == idx);
        if (std::isnan(val)) VJ_CHECK(std::isnan(o.max_val));
        else VJ_CHECK(o.max_val == val);
    }
}

std::vector<size_t> identity(size_t n) {
    std::vector<size_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = i;
    return v;
}

} // namespace

int main() {
    // ---- 8-byte payload: packs, round-trips, no padding -------------------------------------------------------
    ArgmaxPair packed{1.5f, 86976u};
    uint8_t bytes[sizeof(ArgmaxPair)];
    std::memcpy(bytes, &packed, sizeof bytes);
    uint32_t low = 0, high = 0;
    std::memcpy(&low, bytes, 4);
    std::memcpy(&high, bytes + 4, 4);
    VJ_CHECK(low == 0x3FC00000u);  // 1.5f
    VJ_CHECK(high == 86976u);
    // Nothing is normalised on the way through: -0.0f keeps its sign bit, a NaN keeps its payload, -inf its
    // exponent, and the index its full 32 bits. A float widened to double would not survive the memcmp.
    const ArgmaxPair patterns[4] = {{-0.0f, 7u}, {std::nanf(""), 9u}, {kNegInf, kRows - 1}, {0.0f, 0u}};
    for (const ArgmaxPair& p : patterns) {
        uint8_t wire[sizeof(ArgmaxPair)];
        ArgmaxPair back{};
        std::memcpy(wire, &p, sizeof wire);
        std::memcpy(&back, wire, sizeof wire);
        VJ_CHECK(std::memcmp(&p, &back, sizeof(ArgmaxPair)) == 0);
    }
    Mailbox warm;
    std::memset(&warm, 0, sizeof warm);
    const std::vector<ArgmaxPair> even_epoch{{1.0f, 11u}, {2.0f, 22u}, {3.0f, 33u}};
    const std::vector<ArgmaxPair> odd_epoch{{-1.0f, 44u}, {-2.0f, 55u}, {-3.0f, 66u}};
    publish(warm, 4, even_epoch);
    publish(warm, 5, odd_epoch);  // bank 1: must not disturb bank 0, the previous token's records
    const auto got_odd = receive(warm, 5), got_even = receive(warm, 4);
    for (uint32_t r = 0; r < kRanks; ++r) {
        VJ_CHECK(std::memcmp(&got_odd[r], &odd_epoch[r], sizeof(ArgmaxPair)) == 0);
        VJ_CHECK(std::memcmp(&got_even[r], &even_epoch[r], sizeof(ArgmaxPair)) == 0);
    }
    std::printf("[PASS] 8-byte ArgmaxPair pack: float + uint32_t, %zu B aligned %zu, field offsets 0/4,"
                " epoch banks round-trip\n",
                sizeof(ArgmaxPair), alignof(ArgmaxPair));

    // ---- TP=3 partition of the LM head ---------------------------------------------------------------
    // 248320 logits at quantum 64 are 3880 tiles, and the minimax split hands 1359 / 1162 / 1359 of them to
    // the three ranks: 86976 / 74368 / 86976 rows, each rank carrying its own row_offset into the mailbox.
    const std::vector<Range> parts = vegajet::shard::minimax_rows(kRows, 64, {871.0, 745.0, 871.0});
    VJ_CHECK(parts.size() == kRanks);
    const uint64_t want_rows[kRanks] = {86976, 74368, 86976};
    uint64_t cursor = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        VJ_CHECK(parts[r].begin == cursor && parts[r].size() == want_rows[r]);
        cursor = parts[r].end;
    }
    VJ_CHECK(cursor == kRows);
    std::printf("[PASS] TP=3 minimax LM-head rows: %llu / %llu / %llu (sum %llu of N=%u, q=64)\n",
                static_cast<unsigned long long>(parts[0].size()), static_cast<unsigned long long>(parts[1].size()),
                static_cast<unsigned long long>(parts[2].size()), static_cast<unsigned long long>(cursor), kRows);

    // ---- exact ties across the rank boundaries -------------------------------------------------------
    // Every logit starts below the planted maxima, so the only ties are the constructed ones.
    {
        std::vector<float> logits(kRows, -1.0f);
        const uint32_t b01 = static_cast<uint32_t>(parts[0].end);  // first row of rank 1
        const uint32_t b12 = static_cast<uint32_t>(parts[1].end);  // first row of rank 2
        // A tie straddling rank 0 / 1: the smaller global index is the last row of rank 0.
        logits[b01 - 1] = 8.0f;
        logits[b01] = 8.0f;
        expect_winner(rank_pairs(logits, parts), b01 - 1, 8.0f);
        // A tie straddling rank 1 / 2: the winner lives on the slower middle rank.
        logits[b01 - 1] = -1.0f;
        logits[b01] = -1.0f;
        logits[b12 - 1] = 9.0f;
        logits[b12] = 9.0f;
        expect_winner(rank_pairs(logits, parts), b12 - 1, 9.0f);
        // Full three-way tie: one row of every rank, all three values identical.
        logits.assign(kRows, -1.0f);
        logits[100] = 10.0f;
        logits[100000] = 10.0f;
        logits[kRows - 5] = 10.0f;
        expect_winner(rank_pairs(logits, parts), 100, 10.0f);
        // Three-way tie that excludes rank 0: rank 1 holds the smallest index of the tied set.
        logits.assign(kRows, -1.0f);
        logits[50000] = 7.5f;
        logits[100000] = 11.0f;
        logits[kRows - 7] = 11.0f;
        expect_winner(rank_pairs(logits, parts), 100000, 11.0f);
        // A strictly larger value on the later rank still wins: the tie-break only breaks exact ties.
        logits.assign(kRows, -1.0f);
        logits[b12 - 1] = 4.0f;
        logits[b12] = 4.5f;
        expect_winner(rank_pairs(logits, parts), b12, 4.5f);
        std::printf("[PASS] exact ties across rank boundaries 0/1, 1/2 and a three-way tie ->"
                    " the globally smallest index\n");
    }

    // ---- NaN, -inf and signed zeros ------------------------------------------------------------------
    {
        std::vector<float> logits(kRows, -1.0f);
        // A NaN logit never wins over a real value, even when it sits on the rank that holds the max.
        logits[100000] = std::nanf("");
        logits[150000] = 6.0f;
        logits[10] = 5.0f;
        logits[kRows - 3] = 5.5f;
        expect_winner(rank_pairs(logits, parts), 150000, 6.0f);
        // ... nor when it is the numerically "largest" bit pattern in the vocabulary, tied against a real max.
        logits.assign(kRows, -1.0f);
        logits[86975] = std::nanf("");
        logits[10] = 5.0f;
        logits[200000] = 5.0f;
        expect_winner(rank_pairs(logits, parts), 10, 5.0f);
        // A rank of nothing but NaNs (rank 1) is survived by a real value on another rank.
        logits.assign(kRows, kNegInf);
        for (uint64_t i = parts[1].begin; i < parts[1].end; ++i) logits[static_cast<size_t>(i)] = std::nanf("");
        logits[3] = -7.0f;
        expect_winner(rank_pairs(logits, parts), 3, -7.0f);
        // -inf wins only when every rank is -inf, and then the tie-break picks global index 0.
        logits.assign(kRows, kNegInf);
        expect_winner(rank_pairs(logits, parts), 0, kNegInf);
        // A single finite logit anywhere takes it, from any rank.
        logits.assign(kRows, kNegInf);
        logits[kRows - 1] = -3.0e38f;
        expect_winner(rank_pairs(logits, parts), kRows - 1, -3.0e38f);
        // Signed zeros compare equal and fall to the index tie-break, in both sign orders.
        logits.assign(kRows, -1.0f);
        logits[86975] = 0.0f;
        logits[86976] = -0.0f;
        expect_winner(rank_pairs(logits, parts), 86975, 0.0f);
        logits.assign(kRows, -1.0f);
        logits[86975] = -0.0f;
        logits[86976] = 0.0f;
        expect_winner(rank_pairs(logits, parts), 86975, 0.0f);
        VJ_CHECK(!wins(ArgmaxPair{0.0f, 5u}, ArgmaxPair{-0.0f, 4u}));  // equal value -> the larger index loses
        VJ_CHECK(wins(ArgmaxPair{-0.0f, 4u}, ArgmaxPair{0.0f, 5u}));
        VJ_CHECK(!wins(ArgmaxPair{std::nanf(""), 1u}, ArgmaxPair{1.0f, 2u}));
        VJ_CHECK(wins(ArgmaxPair{1.0f, 2u}, ArgmaxPair{std::nanf(""), 1u}));
        VJ_CHECK(std::isnan(tree({ArgmaxPair{std::nanf(""), 7u}, ArgmaxPair{std::nanf(""), 3u}}, wins).max_val));
        // The literal kernel predicate agrees with the NaN-aware one on every input that holds a number.
        for (uint32_t i = 0; i < 200; ++i) {
            const ArgmaxPair a{static_cast<float>(i % 7) - 3.0f, i * 3u};
            const ArgmaxPair b{static_cast<float>(i % 5) - 2.0f, i * 5u};
            VJ_CHECK(wins(a, b) == wins_ieee(a, b));
        }
        std::printf("[PASS] NaN never outranks a real logit; -inf wins only unanimously (index 0);"
                    " +0.0 == -0.0 ties by index\n");
    }

    // ---- order independence (associativity + commutativity) ------------------------------------------
    // Fixed seed: thousands of cases over the real three-way rank split, drawn from a tiny value set so exact
    // ties (with NaN, -inf and signed zeros mixed in) hit the fold constantly, plus a duplicate planted on each
    // boundary. Every order must return the same 8 bytes, and that pair must equal a one-pass scan of the
    // candidates over the -inf floor that index 0 carries.
    {
        std::mt19937 rng(20251206u);
        const float pool[10] = {kNegInf, -2.0f, -0.0f, 0.0f, 1.0f, 1.0f, 2.5f, 3.0f, std::nanf(""), 4.0f};
        const uint32_t span[kRanks] = {24, 20, 24};
        std::vector<ArgmaxPair> cand[kRanks];
        std::vector<ArgmaxPair> pairs, all;
        uint64_t nan_draws = 0, tie_wins = 0;
        for (uint32_t c = 0; c < 4000; ++c) {
            for (auto& v : cand) v.clear();
            for (uint32_t r = 0; r < kRanks; ++r) {
                const uint64_t lo = parts[r].begin + rng() % 16u;
                for (uint32_t i = 0; i < span[r]; ++i) {
                    const float v = pool[rng() % 10u];
                    if (std::isnan(v)) ++nan_draws;
                    cand[r].push_back({v, static_cast<uint32_t>(lo + i)});
                }
                // Exact tie straddling this boundary: the next rank's first row repeats this rank's first value.
                if (r + 1 < kRanks)
                    cand[r + 1].push_back({cand[r].front().max_val, static_cast<uint32_t>(parts[r + 1].begin)});
            }
            pairs.clear();
            all.clear();
            for (uint32_t r = 0; r < kRanks; ++r) {
                pairs.push_back(local_pair_of(cand[r], static_cast<uint32_t>(parts[r].begin)));
                all.insert(all.end(), cand[r].begin(), cand[r].end());
            }
            const auto outs = reduce_orders(pairs, c);
            const ArgmaxPair& w = outs.front();
            for (const ArgmaxPair& o : outs) VJ_CHECK(std::memcmp(&o, &w, sizeof(ArgmaxPair)) == 0);
            // The winner beats every published pair (the definition of a reduce result) ...
            for (const ArgmaxPair& p : pairs)
                if (std::memcmp(&p, &w, sizeof(ArgmaxPair)) != 0) VJ_CHECK(wins(w, p));
            // ... and it is the smallest-index maximum over the whole vocabulary: a one-pass scan of the
            // candidates folded against the -inf floor at index 0.
            ArgmaxPair scan{kNegInf, 0u};
            uint32_t tied = 0;
            for (const ArgmaxPair& p : all) {
                if (wins(p, scan)) scan = p;
                if (p.max_val == w.max_val) ++tied;
            }
            VJ_CHECK(std::memcmp(&scan, &w, sizeof(ArgmaxPair)) == 0);
            if (tied > 1) ++tie_wins;
        }
        std::printf("[PASS] order independence: 4000 cases x 6 fold orders (rank, reverse, tree, 3 shuffles)"
                    " identical bit-for-bit and equal to a one-pass scan (%llu NaN draws, %llu cases decided"
                    " by a tie)\n",
                    static_cast<unsigned long long>(nan_draws), static_cast<unsigned long long>(tie_wins));
    }

    // ---- the same on full-size logits, where a whole rank is folded at once ---------------------------
    {
        std::mt19937 rng(2718281u);
        for (uint32_t c = 0; c < 4; ++c) {
            std::vector<float> logits(kRows);
            for (size_t i = 0; i < logits.size(); ++i) logits[i] = static_cast<float>(rng() % 4u);  // quarter steps
            const auto outs = reduce_orders(rank_pairs(logits, parts), c);
            for (const ArgmaxPair& o : outs) VJ_CHECK(std::memcmp(&o, &outs.front(), sizeof(ArgmaxPair)) == 0);
            uint32_t best = 0;
            for (uint32_t i = 1; i < kRows; ++i)
                if (logits[i] > logits[best] || (logits[i] == logits[best] && i < best)) best = i;
            VJ_CHECK(outs.front().global_vocab_idx == best && outs.front().max_val == logits[best]);
        }
        std::printf("[PASS] 4 full-size (N=%u) reduces over the real 86976/74368/86976 split match a serial scan\n",
                    kRows);
    }

    // ---- negative control: a largest-index tie-break must not survive these cases --------------------
    {
        const std::vector<ArgmaxPair> pairs{{8.0f, 86975u}, {8.0f, 86976u}, {-1.0f, 0u}};
        const uint32_t good = fold(pairs, identity(pairs.size()), wins).global_vocab_idx;
        const uint32_t bad = fold(pairs, identity(pairs.size()), wins_largest_idx).global_vocab_idx;
        VJ_CHECK(good == 86975u && bad == 86976u && good != bad);
        // Load-bearing on its own: reverse the published order and the flipped operator still picks its wrong
        // winner, so the disagreement is the tie-break and not the fold order.
        const std::vector<size_t> rev{2, 1, 0};
        VJ_CHECK(fold(pairs, rev, wins).global_vocab_idx == 86975u);
        VJ_CHECK(fold(pairs, rev, wins_largest_idx).global_vocab_idx == 86976u);
        std::printf("[PASS] negative control: largest-index tie-break returns %u where the tropical reduce"
                    " returns %u\n",
                    bad, good);
    }

    std::printf("[PASS] test_tropical_argmax: ABI, TP=3 partition, boundary ties, NaN/-inf/+-0,"
                " order independence, negative control\n");
    return 0;
}
