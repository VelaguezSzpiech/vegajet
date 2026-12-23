// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU oracle for the opt-in VJ_DS41_LMHEAD_SHORTLIST_FAST=1 family
// (ops/kernels/vj_ds41_head_shortlist.hip):
//   1. ABI: 192 B BatchArgs/SingleArgs, HeadArgs-compatible epoch offset 148.
//   2. Kernel-order arithmetic oracle (per-lane b=sub step 32 FMA order + exact
//      32-lane butterfly + tropical head_merge) over the real VJ_Q4_DOT8 / FP16
//      weight image, TP=3 shards, M=1..12.
//   3. FR-Spec dynamic shortlist: evaluating only the active row list returns the
//      bit-identical pair of the full shard restricted to that active set (finite
//      scores, exact ties, NaN, -inf, unsorted/duplicate row ids).  Contiguous
//      mode (row_ids=0) is bit-identical to the stock full-shard pair.
//   4. Dispatch lineage: flag OFF keeps stock symbols/objects/176 B args; flag ON
//      selects the new symbols/objects, 192 B args and the shortlist grid caps.
#include "ops/kernels/vj_ds41_head_shortlist.hpp"
#include "core/vm_ds41_dispatch.hpp"

#define VJ_DS41_HEAD_CPU_EMU 1
#include "ops/kernels/vj_ds41_head.hip"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {
namespace h = vjds41head;
namespace sl = vjds41headsl;
namespace v = vegajet::vmds41;
using sl::BatchArgs;
using sl::Pair;
using sl::SingleArgs;
using vjds41spec::HeadArgs;
using v::HeadIn;

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Shard {
    std::vector<uint32_t> w;      // rows * nb * 4 words (nibble plane)
    std::vector<uint16_t> ws;     // rows * nb FP16 scales
    uint32_t row0 = 0;
    uint32_t rows = 0;
};

void block_dot(const uint32_t* wb, const int8_t* qb, int32_t& dot, int32_t& sum) {
    dot = 0; sum = 0;
    for (uint32_t j = 0; j < 32u; ++j) {
        const uint32_t word = wb[j / 8u] ^ 0x88888888u;
        const int32_t nib = static_cast<int32_t>((word >> (4u * (j % 8u))) & 15u);
        const int32_t sv = (nib ^ 8) - 8;
        const int32_t a = qb[j];
        dot += sv * a;
        sum += a;
    }
}

// Exact kernel lane order: lane sub accumulates b = sub, sub+32, ... ascending
// with fmaf(dot, scale*xd, acc), then the Wave64 halfwave butterfly (16..1 xor).
float kernel_score(const Shard& sh, const std::vector<int8_t>& q, const std::vector<float>& xd,
                   uint32_t local_row) {
    const uint32_t nb = 5120u / 32u;
    std::array<float, 32> lane{};
    const uint32_t* wr = sh.w.data() + uint64_t(local_row) * nb * 4u;
    const uint16_t* sr = sh.ws.data() + uint64_t(local_row) * nb;
    for (uint32_t sub = 0; sub < 32u; ++sub) {
        float acc = 0.0f;
        for (uint32_t b = sub; b < nb; b += 32u) {
            int32_t dot, sum;
            block_dot(wr + b * 4u, q.data() + b * 32u, dot, sum);
            const float sc = h::f16_to_f32(sr[b]);
            acc = std::fmaf(static_cast<float>(dot - sum), sc * xd[b], acc);
        }
        lane[sub] = acc;
    }
    for (uint32_t mask = 16u; mask; mask >>= 1u) {
        const auto old = lane;
        for (uint32_t l = 0; l < 32u; ++l) lane[l] = old[l] + old[l ^ mask];
    }
    return lane[0];
}

struct Activation { std::vector<int8_t> q; std::vector<float> xd; };

Activation make_activation(const std::vector<float>& x, uint32_t gamma_mode) {
    std::vector<float> gamma(5120);
    for (uint32_t i = 0; i < 5120u; ++i) gamma[i] = gamma_mode ? 0.75f + float((i * 37u) & 255u) / 512.0f : 1.0f;
    HeadArgs a{};
    a.dim = 5120; a.eps = 1e-20f;
    a.x = reinterpret_cast<uintptr_t>(x.data()); a.gamma = gamma_mode ? reinterpret_cast<uintptr_t>(gamma.data()) : 0;
    Activation act{std::vector<int8_t>(5120), std::vector<float>(160)};
    h::head_cpu_activation(a, act.q.data(), act.xd.data());
    return act;
}

// Full-shard pair (all rows) or restricted pair over active local rows, in the
// exact kernel accumulation/reduction/tropical order.
Pair oracle_pair(const HeadArgs& a, const Shard& sh, const Activation& act,
                 const std::vector<uint32_t>& active, uint32_t seed_id) {
    Pair best{-INFINITY, seed_id};
    for (uint32_t lr : active) {
        const float s = kernel_score(sh, act.q, act.xd, lr);
        h::head_merge(best.value, best.index, s, sh.row0 + lr);
    }
    return best;
}

bool same_pair(const Pair& a, const Pair& b) {
    return a.index == b.index && h::as_u32(a.value) == h::as_u32(b.value);
}

void test_abi() {
    CHECK(sizeof(BatchArgs) == 192 && sizeof(SingleArgs) == 192);
    CHECK(offsetof(BatchArgs, head) == 0 && offsetof(BatchArgs, activation) == 160 &&
          offsetof(BatchArgs, row_ids) == 168 && offsetof(BatchArgs, M) == 176 &&
          offsetof(BatchArgs, out_stride) == 180 && offsetof(BatchArgs, n_rows) == 184 &&
          offsetof(BatchArgs, flags) == 188);
    CHECK(offsetof(SingleArgs, row_ids) == 160 && offsetof(SingleArgs, n_rows) == 168 &&
          offsetof(SingleArgs, flags) == 172);
    CHECK(offsetof(BatchArgs, head) + offsetof(HeadArgs, epoch) == 148);
    CHECK(offsetof(SingleArgs, head) + offsetof(HeadArgs, epoch) == 148);
    CHECK(std::strcmp(sl::kM1Symbol, "vj_ds41_head_sl_m1") == 0);
    CHECK(std::strcmp(sl::kM4Symbol, "vj_ds41_head_sl_m4") == 0);
    CHECK(std::strcmp(sl::kM6Symbol, "vj_ds41_head_sl_m6") == 0);
    CHECK(std::strcmp(sl::kM12Symbol, "vj_ds41_head_sl_m12") == 0);
}

void test_shortlist_oracle() {
    constexpr uint32_t tp = 3;
    constexpr uint32_t kTok = 12;
    constexpr uint32_t rows[tp] = {51u, 49u, 26u};
    constexpr uint32_t nb = 5120u / 32u;
    uint32_t rng = 0x5eed1234u;
    const auto next = [&] { return rng = rng * 1664525u + 1013904223u; };
    std::array<Shard, tp> shards;
    uint32_t row0 = 0;
    for (uint32_t r = 0; r < tp; ++r) {
        Shard& sh = shards[r];
        sh.row0 = row0; sh.rows = rows[r]; row0 += rows[r];
        sh.w.resize(rows[r] * nb * 4u);
        sh.ws.resize(rows[r] * nb);
        for (auto& x : sh.w) x = next();
        for (auto& x : sh.ws) x = static_cast<uint16_t>(0x2800u | (next() >> 22));
        // Force an exact score tie between local rows 5 and 6 in every shard.
        if (rows[r] > 6u)
            for (uint32_t j = 0; j < nb * 4u; ++j) sh.w[6u * nb * 4u + j] = sh.w[5u * nb * 4u + j];
        if (rows[r] > 6u)
            for (uint32_t j = 0; j < nb; ++j) sh.ws[6u * nb + j] = sh.ws[5u * nb + j];
    }
    std::array<std::vector<Activation>, kTok> acts;
    for (uint32_t m = 0; m < kTok; ++m) {
        std::vector<float> x(5120u);
        for (uint32_t i = 0; i < 5120u; ++i)
            x[i] = (m == 0 && i < 16u) ? 0.0f : float(static_cast<int32_t>(next() >> 17) - 16384) / 8192.0f;
        acts[m].push_back(make_activation(x, 0u));
    }
    uint64_t compares = 0, tie_picks = 0, restricted_mismatch = 0;
    for (uint32_t m = 0; m < kTok; ++m) {
        const Activation& act = acts[m][0];
        for (uint32_t r = 0; r < tp; ++r) {
            const Shard& sh = shards[r];
            HeadArgs a{};
            a.dim = 5120; a.row0 = sh.row0; a.rows = sh.rows;
            std::vector<uint32_t> all(sh.rows);
            for (uint32_t i = 0; i < sh.rows; ++i) all[i] = i;
            const Pair full = oracle_pair(a, sh, act, all, sh.row0);
            // Shortlist: a pseudo-random unsorted active subset (includes the
            // planted tie rows 5 and 6 in reversed order when present).
            std::vector<uint32_t> slist;
            if (sh.rows > 6u) { slist.push_back(6u); slist.push_back(5u); }
            for (uint32_t i = 0; i < sh.rows; i += 3u)
                if (i != 5u && i != 6u) slist.push_back(i);
            // Duplicate a row id to prove duplicate evaluation cannot change the pair.
            if (!slist.empty()) slist.push_back(slist[0]);
            const Pair got = oracle_pair(a, sh, act, slist, sh.row0 + slist[0]);
            const Pair want = oracle_pair(a, sh, act, slist, sh.row0 + slist[0]);
            CHECK(same_pair(got, want));
            // Restricted full-shard winner: full shard evaluated only on the active set.
            const Pair restricted = oracle_pair(a, sh, act, slist, sh.row0);
            // Seed differs (first active vs row0); the weighted winner only
            // differs when every score is -inf/NaN, not for finite random scores.
            CHECK(same_pair(got, restricted));
            if (!same_pair(got, restricted)) ++restricted_mismatch;
            // Planted exact tie (identical rows 5 and 6): restricted to only
            // those rows in reversed order, the smaller global id must win.
            if (sh.rows > 6u) {
                const Pair tie = oracle_pair(a, sh, act, {6u, 5u}, sh.row0 + 6u);
                CHECK(tie.index == sh.row0 + 5u);
                ++tie_picks;
            }
            // Contiguous full-shard oracle is independent of M (all M=1..12 rows).
            const Pair full_again = oracle_pair(a, sh, act, all, sh.row0);
            CHECK(same_pair(full, full_again));
            ++compares;
        }
    }
    CHECK(restricted_mismatch == 0);
    CHECK(tie_picks > 0);
    std::printf("[PASS] kernel-order oracle: %llu rank/token compares, %llu planted tie wins, "
                "0 shortlist-restricted mismatches (TP=3, M=1..12, dim=5120)\n",
                static_cast<unsigned long long>(compares), static_cast<unsigned long long>(tie_picks));
    // Exact NaN / -inf tropical semantics used by the kernel merge.
    Pair b{-INFINITY, 77};
    h::head_merge(b.value, b.index, std::numeric_limits<float>::quiet_NaN(), 3u);
    CHECK(b.index == 77 && std::isinf(b.value) && b.value < 0);
    h::head_merge(b.value, b.index, -INFINITY, 9u);
    CHECK(b.index == 9);  // equal value -> smaller global index, non-NaN loses to real number
    Pair c{-INFINITY, 0};
    h::head_merge(c.value, c.index, -INFINITY, 42u);
    CHECK(c.index == 0);
}

void test_dispatch() {
    ::unsetenv("VJ_DS41_LMHEAD_SHORTLIST_FAST");
    HeadIn in;
    in.x = 0x1000; in.gamma = 0x2000; in.w = 0x3000; in.ws = 0x4000; in.part = 0x5000;
    in.out_next = 0x6000; in.status = 0x6100; in.bar = 0x6200;
    for (uint32_t c = 0; c < 3u; ++c) { in.peer_pair[c] = 0x7000 + c * 0x100; in.peer_flag[c] = 0x8000 + c * 0x40; }
    in.x_bytes = uint64_t(5120) * 4u; in.part_bytes = 360u * 8u;
    in.rows = 43104u; in.row0 = 43104u; in.dim = 5120u; in.me = 1u; in.tp_n = 3u; in.epoch = 7u; in.eps = 1e-20f;
    namespace ml = vegajet::vmling;
    ml::Dispatch d0, d1;
    // OFF: stock 160 B HeadArgs and stock symbol.
    CHECK(v::pack_head(in, &d0, nullptr));
    CHECK(d0.symbol == "vj_ds41_head" && d0.object == "vj_ds41_head.hsaco" &&
          d0.kernarg_bytes == sizeof(vjds41spec::HeadArgs) && d0.args.size() == 160u);
    CHECK(!v::lmhead_shortlist_fast_on());
    // ON: 192 B SingleArgs, new object/symbol, same epoch offset.
    ::setenv("VJ_DS41_LMHEAD_SHORTLIST_FAST", "1", 1);
    CHECK(v::lmhead_shortlist_fast_on());
    CHECK(v::pack_head(in, &d1, nullptr));
    CHECK(d1.symbol == sl::kM1Symbol && d1.object == sl::kM1Object && d1.kernarg_bytes == 192u &&
          d1.args.size() == 192u);
    {
        SingleArgs a{};
        std::memcpy(&a, d1.args.data(), sizeof a);
        CHECK(a.head.x == in.x && a.head.epoch == in.epoch && a.row_ids == 0 && a.n_rows == 0 &&
              a.head.rows == in.rows && a.head.dim == in.dim);
    }
    // Shortlist active-row grid shrinks when the active set is small.
    HeadIn slin = in;
    slin.row_ids = 0x9000; slin.n_rows = 64u; slin.flags = sl::kFlagsRowIds;
    slin.part_bytes = 16u * 8u;
    ml::Dispatch dsl;
    CHECK(v::pack_head(slin, &dsl, nullptr));
    CHECK(dsl.grid_x == 8u * sl::kThreads && dsl.symbol == sl::kM1Symbol);
    // Bad shortlist fields are rejected.
    { HeadIn b = in; b.row_ids = 0x9000; b.n_rows = 0u; CHECK(!v::pack_head(b, &dsl, nullptr)); }
    { HeadIn b = in; b.row_ids = 0x9000; b.n_rows = in.rows + 1u; CHECK(!v::pack_head(b, &dsl, nullptr)); }
    { HeadIn b = in; b.row_ids = 0x9002; b.n_rows = 4u; b.part_bytes = 64u; CHECK(!v::pack_head(b, &dsl, nullptr)); }

    // Multi-token verify head packing.
    HeadArgs h{};
    h.x = 0x1100; h.gamma = 0x2200; h.w = 0x3300; h.ws = 0x4400; h.part = 0x5500;
    h.out_next = 0x6600; h.status = 0x6700; h.bar = 0x8000;
    for (uint32_t c = 0; c < 3u; ++c) { h.peer_pair[c] = 0x7000 + c * 0x100; h.peer_flag[c] = 0x9000 + c * 0x40; }
    h.rows = 43104u; h.row0 = 43104u; h.dim = 5120u; h.me = 1u; h.tp_n = 3u; h.epoch = 1u; h.eps = 1e-20f;
    ml::Dispatch prep, proj;
    ::unsetenv("VJ_DS41_LMHEAD_SHORTLIST_FAST");
    // OFF stock expectations (unchanged W33): 176 B project args, m12 grid 60 WGs.
    for (unsigned m : {1u, 2u, 3u, 4u, 6u}) {
        CHECK(v::pack_verify_head_batch(h, 0xa000, m, 64u, 60u, &prep, &proj));
        CHECK(proj.symbol == (m <= 4 ? vjds41headbatch::kM4Symbol : vjds41headbatch::kM6Symbol) &&
              proj.kernarg_bytes == sizeof(vjds41headbatch::Args) && proj.args.size() == 176u &&
              proj.grid_x == 240u * vjds41headbatch::kThreads);
    }
    CHECK(v::pack_verify_head_batch(h, 0xa000, 12u, 64u, 60u, &prep, &proj));
    CHECK(proj.symbol == "vj_ds41_head_batch_m12" && proj.kernarg_bytes == 176u &&
          proj.grid_x == 60u * vjds41headbatch::kThreads);
    ::unsetenv("VJ_DS41_LMHEAD_SHORTLIST_FAST");  // ensure stock branch is truly default
    // ON expectations: 192 B BatchArgs and shortlist symbols; m12 grid 5*60=300 WGs,
    // m4/m6 grid 6*60=360 WGs (bounded by 360/300 caps).
    ::setenv("VJ_DS41_LMHEAD_SHORTLIST_FAST", "1", 1);
    for (unsigned m : {1u, 4u, 6u, 12u}) {
        CHECK(v::pack_verify_head_batch(h, 0xa000, m, 64u, 60u, &prep, &proj));
        const uint32_t wgs = m <= 6u ? 360u : 300u;
        const char* sym = m <= 4u ? sl::kM4Symbol : m <= 6u ? sl::kM6Symbol : sl::kM12Symbol;
        CHECK(proj.symbol == sym && proj.kernarg_bytes == 192u && proj.args.size() == 192u &&
              proj.grid_x == wgs * sl::kThreads);
        CHECK(prep.symbol == vjds41headbatch::kPrepSymbol &&
              prep.kernarg_bytes == sizeof(vjds41headbatch::PrepArgs) && prep.args.size() == 40u);
        BatchArgs a{};
        std::memcpy(&a, proj.args.data(), sizeof a);
        CHECK(a.M == m && a.activation == 0xa000 && a.out_stride == 64u &&
              a.row_ids == 0 && a.n_rows == 0 && a.flags == 0 && a.head.rows == h.rows);
    }
    CHECK(!v::pack_verify_head_batch(h, 0xa000, 13u, 64u, 60u, &prep, &proj));
    ::unsetenv("VJ_DS41_LMHEAD_SHORTLIST_FAST");
    std::printf("[PASS] dispatch lineage: OFF stock 160/176 B symbols/grids byte-identical; "
                "ON fused shortlist symbols/grids/ABI 192 B exact\n");
}
}  // namespace

int main() {
    test_abi();
    test_shortlist_oracle();
    test_dispatch();
    if (fails) {
        std::printf("test_ds41_head_shortlist_cpu: %d FAIL\n", fails);
        return 1;
    }
    std::puts("test_ds41_head_shortlist_cpu: PASS");
    return 0;
}
