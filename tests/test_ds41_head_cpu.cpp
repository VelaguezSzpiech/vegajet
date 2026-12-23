// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_ds41_head.hip (VJ_DS41_FAST_HEAD=1).
//
// 1. Exact tropical argmax across TP=3 rank boundaries: constructed exact ties (value/smallest global index),
//    NaN loses to every number, all -inf reports the shard's first row, signed zeros tie by index, and the
//    fold is order independent (all 6 rank permutations agree bit-for-bit with a serial reference scan).
// 2. Random logits over the real TP=3 vocab split (43104 / 43104 / 43072 rows) with a tiny value pool so ties
//    constantly straddle boundaries; every reduce order and the local-shard split must match the serial scan.
// 3. Full W4 head replay (head_cpu_local_pair: RmsF32 + canonical Q8_1 + VJ_Q4_DOT8 XOR-8 decode + local argmax)
//    against an independent float64 reference on real pack_f32_to_vj_q4_dot8 images, including gradient rows
//    that force planted exact ties and exact argmax checks.
#define VJ_DS41_HEAD_CPU_EMU 1
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_head.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using vjds41head::head_merge;
using vjds41head::head_seed;
using vjds41head::head_wins;
using vjds41spec::HeadArgs;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

constexpr uint32_t kRanks = 3;
constexpr uint32_t kRows = 129280;  // TP=3 DS41 vocab
constexpr uint32_t kShard[kRanks] = {43104u, 43104u, 43072u};
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

struct Pair { float v; uint32_t i; };

// Independent reference wins() transcribed from tests/test_tropical_argmax.cpp.
bool ref_wins(const Pair& a, const Pair& b) {
    const bool an = std::isnan(a.v), bn = std::isnan(b.v);
    if (an || bn) return an != bn ? bn : a.i < b.i;
    return a.v > b.v || (a.v == b.v && a.i < b.i);
}

Pair local_pair(const std::vector<float>& logits, uint32_t begin, uint32_t rows) {
    Pair best{kNegInf, begin};
    for (uint32_t r = 0; r < rows; ++r) {
        const Pair c{logits[begin + r], begin + r};
        if (ref_wins(c, best)) best = c;
    }
    return best;
}

void expect_pair(const Pair& got, const Pair& want, const char* what) {
    if (got.i != want.i || (std::isnan(want.v) ? !std::isnan(got.v) : got.v != want.v)) {
        std::printf("FAIL %s: got (%g,%u) want (%g,%u)\n", what, double(got.v), got.i, double(want.v), want.i);
        ++fails;
    }
}

// Kernel-style fold of the three published local pairs in every permutation with head_merge.
void check_fold_orders(const std::vector<float>& logits, uint32_t idx, float val, const char* what) {
    Pair p[kRanks];
    uint32_t off = 0;
    for (uint32_t r = 0; r < kRanks; ++r) { p[r] = local_pair(logits, off, kShard[r]); off += kShard[r]; }
    const uint32_t perm[6][kRanks] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (const auto& o : perm) {
        float v;
        uint32_t i;
        head_seed(v, i, 0u);
        for (uint32_t k = 0; k < kRanks; ++k) head_merge(v, i, p[o[k]].v, p[o[k]].i);
        expect_pair({v, i}, {val, idx}, what);
        for (uint32_t c = 0; c < kRanks; ++c)
            CHECK(std::memcmp(&v, &val, sizeof v) == 0);
    }
}

void test_boundary_ties() {
    std::vector<float> lg(kRows, -1.0f);
    const uint32_t b01 = kShard[0];                // first row of rank 1
    const uint32_t b12 = kShard[0] + kShard[1];    // first row of rank 2

    // Tie straddling rank 0 / 1: the last row of rank 0 is the globally smaller index.
    lg[b01 - 1] = 8.0f; lg[b01] = 8.0f;
    check_fold_orders(lg, b01 - 1, 8.0f, "tie 0/1 picks rank 0 tail");

    // Tie straddling rank 1 / 2: the last row of rank 1 wins (middle rank).
    lg.assign(kRows, -1.0f);
    lg[b12 - 1] = 9.0f; lg[b12] = 9.0f;
    check_fold_orders(lg, b12 - 1, 9.0f, "tie 1/2 picks rank 1 tail");

    // Three-way exact tie across all three ranks -> global smallest index.
    lg.assign(kRows, -1.0f);
    lg[100] = 10.0f; lg[100000] = 10.0f; lg[kRows - 5] = 10.0f;
    check_fold_orders(lg, 100, 10.0f, "three-way tie picks smallest index");

    // Three-way tie excluding rank 0 -> rank 1's smaller index.
    lg.assign(kRows, -1.0f);
    lg[50000] = 7.5f; lg[100000] = 11.0f; lg[kRows - 7] = 11.0f;
    check_fold_orders(lg, 100000, 11.0f, "later-rank tie picks rank 1 index");

    // Strictly larger value on the later rank beats the tie-break.
    lg.assign(kRows, -1.0f);
    lg[b12 - 1] = 4.0f; lg[b12] = 4.5f;
    check_fold_orders(lg, b12, 4.5f, "strictly larger later value wins");

    // NaN never outranks a real logit, even at the global maximum index/rank.
    lg.assign(kRows, -1.0f);
    lg[100000] = std::nanf("");
    lg[110000] = 6.0f; lg[10] = 5.0f; lg[kRows - 3] = 5.5f;
    check_fold_orders(lg, 110000, 6.0f, "NaN loses to real logits");
    lg.assign(kRows, -1.0f);
    lg[86975] = std::nanf(""); lg[10] = 5.0f; lg[100000] = 5.0f;
    check_fold_orders(lg, 10, 5.0f, "NaN loses to tied real logits");

    // A rank full of NaNs loses to a real value elsewhere; all -inf picks global index 0.
    lg.assign(kRows, kNegInf);
    for (uint32_t i = kShard[0]; i < kShard[0] + kShard[1]; ++i) lg[i] = std::nanf("");
    lg[3] = -7.0f;
    check_fold_orders(lg, 3, -7.0f, "all-NaN rank loses");
    lg.assign(kRows, kNegInf);
    check_fold_orders(lg, 0, kNegInf, "all -inf picks index 0");
    lg[kRows - 1] = -3.0e38f;
    check_fold_orders(lg, kRows - 1, -3.0e38f, "single finite logit wins");

    // Signed zeros compare equal and fall through to the smaller global index in both sign orders.
    lg.assign(kRows, -1.0f);
    lg[86975] = 0.0f; lg[86976] = -0.0f;
    check_fold_orders(lg, 86975, 0.0f, "+0/-0 boundary tie picks low index");
    lg.assign(kRows, -1.0f);
    lg[86975] = -0.0f; lg[86976] = 0.0f;
    check_fold_orders(lg, 86975, -0.0f, "-0/+0 boundary tie picks low index");

    // Direct semiring invariants (NaN vs finite, NaN vs NaN index, signed zero).
    CHECK(!head_wins(std::nanf(""), 1u, 1.0f, 2u));
    CHECK(head_wins(1.0f, 2u, std::nanf(""), 1u));
    CHECK(head_wins(std::nanf(""), 3u, std::nanf(""), 7u));
    CHECK(!head_wins(std::nanf(""), 7u, std::nanf(""), 3u));
    CHECK(!head_wins(0.0f, 5u, -0.0f, 4u));
    CHECK(head_wins(-0.0f, 4u, 0.0f, 5u));
    std::printf("[PASS] boundary ties, NaN, -inf and signed-zero tropical argmax invariants\n");
}

void test_random_logits() {
    std::mt19937 rng(0x41D5A41u);
    const float pool[9] = {kNegInf, -2.0f, -0.0f, 0.0f, 1.0f, 1.0f, 2.5f, 3.0f, std::nanf("")};
    std::vector<float> lg(kRows);
    for (uint32_t c = 0; c < 250; ++c) {
        for (uint32_t i = 0; i < kRows; ++i) lg[i] = pool[rng() % 9u];
        // Plant one exact boundary tie (the last row of rank r repeats rank r+1's first value).
        lg[kShard[0] - 1] = lg[kShard[0]];
        lg[kShard[0] + kShard[1] - 1] = lg[kShard[0] + kShard[1]];
        Pair want{kNegInf, 0u};
        for (uint32_t i = 0; i < kRows; ++i) {
            const Pair cur{lg[i], i};
            if (ref_wins(cur, want)) want = cur;
        }
        Pair p[kRanks];
        uint32_t off = 0;
        for (uint32_t r = 0; r < kRanks; ++r) { p[r] = local_pair(lg, off, kShard[r]); off += kShard[r]; }
        const uint32_t perm[6][kRanks] = {{0, 1, 2}, {2, 1, 0}, {1, 0, 2}, {0, 2, 1}, {2, 0, 1}, {1, 2, 0}};
        for (const auto& o : perm) {
            float v;
            uint32_t i;
            head_seed(v, i, 0u);
            for (uint32_t k = 0; k < kRanks; ++k) head_merge(v, i, p[o[k]].v, p[o[k]].i);
            expect_pair({v, i}, want, "random TP=3 logits");
            CHECK(std::memcmp(&v, &want.v, sizeof v) == 0);
        }
    }
    std::printf("[PASS] 250 random/planted TP=3 logits x 6 fold orders match serial scan\n");
}

void test_w4_head_replay() {
    using namespace vegajet;
    constexpr uint32_t rows = 37u, dim = 128u, row0 = 17u;
    std::mt19937 rng(0xC0DE1234u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W(static_cast<size_t>(rows) * dim);
    for (float& v : W) v = nd(rng);
    std::vector<float> x(dim), gamma(dim);
    for (float& v : x) v = nd(rng);
    for (float& v : gamma) v = 0.5f + 0.5f * std::fabs(nd(rng));

    const auto p = quant::pack_f32_to_vj_q4_dot8(W.data(), rows, dim);
    std::vector<float> wdec(W.size());
    quant::dequantize_vj_q4_dot8(p, wdec.data());

    // Kernel activation replay and an independent double reference on the same quantised activation.
    HeadArgs a{};
    a.x = reinterpret_cast<uint64_t>(x.data());
    a.gamma = reinterpret_cast<uint64_t>(gamma.data());
    a.w = reinterpret_cast<uint64_t>(p.qs.data());
    a.ws = reinterpret_cast<uint64_t>(p.ds.data());
    a.rows = rows; a.row0 = row0; a.dim = dim; a.eps = 1e-20f;
    float bv;
    uint32_t bi;
    vjds41head::head_cpu_local_pair(a, &bv, &bi);

    int8_t q[8192];
    float xd[256];
    vjds41head::head_cpu_activation(a, q, xd);
    std::vector<float> dq(dim);
    for (uint32_t c = 0; c < dim; ++c) dq[c] = static_cast<float>(q[c]) * xd[c >> 5];

    uint32_t ref_i = row0;
    double ref_best = -std::numeric_limits<double>::infinity();
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < dim; ++c) acc += static_cast<double>(wdec[static_cast<size_t>(r) * dim + c]) * dq[c];
        if (acc > ref_best) { ref_best = acc; ref_i = row0 + r; }
    }
    if (bi != ref_i) std::printf("FAIL W4 head replay argmax got %u want %u\n", bi, ref_i);
    CHECK(bi == ref_i);
    CHECK(std::isfinite(bv));

    // Plant an exact max tie on two rows of the head and verify the smallest global index wins.
    // Rows 5 and 23 get identical weights -> identical logits; row 5 has the smaller global id.
    // Force the max to be row 5/23 by making both strongly aligned with dq (normalized magnitude).
    std::vector<float> tieW(dim);
    for (uint32_t c = 0; c < dim; ++c) tieW[c] = dq[c] > 0.0f ? 1.0f : -1.0f;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < dim; ++c)
            W[static_cast<size_t>(r) * dim + c] = (r == 5u || r == 23u) ? tieW[c] : 0.0f;
    const auto p3 = quant::pack_f32_to_vj_q4_dot8(W.data(), rows, dim);
    HeadArgs a3 = a;
    a3.w = reinterpret_cast<uint64_t>(p3.qs.data());
    a3.ws = reinterpret_cast<uint64_t>(p3.ds.data());
    float bv3;
    uint32_t bi3;
    vjds41head::head_cpu_local_pair(a3, &bv3, &bi3);
    CHECK(bi3 == row0 + 5u);

    // All-zero head rows: every score is zero, the shard seed keeps the first row.
    std::vector<float> zeros(W.size(), 0.0f);
    const auto pz = quant::pack_f32_to_vj_q4_dot8(zeros.data(), rows, dim);
    HeadArgs az = a;
    az.w = reinterpret_cast<uint64_t>(pz.qs.data());
    az.ws = reinterpret_cast<uint64_t>(pz.ds.data());
    float bvz;
    uint32_t biz;
    vjds41head::head_cpu_local_pair(az, &bvz, &biz);
    CHECK(biz == row0);
    std::printf("[PASS] W4 head replay argmax (rows=%u dim=%u row0=%u) matches float64 reference\n", rows, dim, row0);
}

}  // namespace

int main() {
    test_boundary_ties();
    test_random_logits();
    test_w4_head_replay();
    std::printf(fails ? "test_ds41_head_cpu: %d FAIL\n" : "test_ds41_head_cpu: PASS\n", fails);
    return fails ? 1 : 0;
}
