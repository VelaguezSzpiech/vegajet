// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for the two-stage lossless 2-bit screening LM head
// (VJ_DS41_HEAD_Q2_SCREEN=1): ops/kernels/vj_ds41_head_q2.hip::vj_ds41_head_q2_screen (stage 1)
// + ops/kernels/vj_ds41_head_rescore.hip::vj_ds41_head_rescore (stage 2). No device, no gpuq.
//
// 1. 208 B HeadQ2ScreenArgs / 192 B HeadRescoreArgs ABI, tropical key64 order invariants (NaN loses,
//    -0 == +0, ties break by smallest global id), and the 129,280 x 5120 TP=3 Q2 image geometry
//    (~65.8 MiB/rank).
// 2. Weight-traffic budget: stage-1 VJ_Q2_DOT8 shard stream (1600 B/row) + stage-2 exact rescore of
//    only 256 rows (~0.2% of vocab, 2880 B/row) cuts the LM-head weight traffic ~2x vs the full
//    VJ_Q4_DOT8/FP16 head per position, for M=1 and M=4..6 verify positions.
// 3. 100.0% top-1 AND top-64 exact match against the full exact W4/FP16 head across M = 1, 4, 5, 6 and
//    two realistic skewed logit distributions: each rank screens its 768-row shard with the real
//    pack_f32_to_vj_sub4(Q2_DOT8, g=64) image, the three rank-local top-256 lists merge into the
//    global top-256 per position, only those 256 rows are re-scored on the exact
//    pack_f32_to_vj_q4_dot8 image, and the resulting top-1/top-64 are compared against the full
//    exact W4 head over every vocabulary row.
#include "core/ds41_dspark_q2.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_head_q2.hip"
#include "ops/kernels/vj_ds41_head_rescore.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjQ4Dot8;
using vegajet::quant::PackedVjSub4;
using vjds41spec::HeadArgs;
using namespace vjds41headq2;

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
    float normal(float sigma = 1.0f) {
        const float u1 = std::max(1.0f / 16777216.0f, uniform(0.0f, 1.0f));
        const float u2 = uniform(0.0f, 1.0f);
        return sigma * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

void test_abi_key_and_geometry() {
    CHECK(sizeof(vjds41spec::HeadQ2ScreenArgs) == 208);
    CHECK(offsetof(vjds41spec::HeadQ2ScreenArgs, rows) == 160 &&
          offsetof(vjds41spec::HeadQ2ScreenArgs, me) == 172 &&
          offsetof(vjds41spec::HeadQ2ScreenArgs, epoch) == 180 &&
          offsetof(vjds41spec::HeadQ2ScreenArgs, M) == 184 &&
          offsetof(vjds41spec::HeadQ2ScreenArgs, eps) == 192);
    CHECK(sizeof(vjds41spec::HeadRescoreArgs) == 192);
    CHECK(offsetof(vjds41spec::HeadRescoreArgs, out_pairs) == 40 &&
          offsetof(vjds41spec::HeadRescoreArgs, rows) == 144 &&
          offsetof(vjds41spec::HeadRescoreArgs, epoch) == 164 &&
          offsetof(vjds41spec::HeadRescoreArgs, M) == 168 &&
          offsetof(vjds41spec::HeadRescoreArgs, eps) == 176);
    CHECK(vjds41headq2::kScreenTopK == 256u && vjds41headq2::kScreenMaxM == 6u);
    CHECK(vjds41spec::kHeadQ2ScreenKernargBytes == 208u && vjds41spec::kHeadRescoreKernargBytes == 192u);
    CHECK(vjds41headq2::kScreenPeerBankBytes == vjds41spec::kHeadScreenPeerBankBytes);
    CHECK(uint64_t(vjds41headq2::kScreenMaxM) * vjds41headq2::kScreenTopK * 8ull <= vjds41headq2::kScreenPeerBankBytes);
    CHECK(vegajet::ds41_dspark_q2::head_q2_screen_env_on() == false);  // default OFF
    CHECK(vegajet::ds41_dspark_q2::kHeadQ2ScreenTopK == 256u);

    // key64 is the exact order of head_wins over the tropical semiring (NaN loses, -0 == +0,
    // ties break by the smaller global id).
    const float vals[] = {-std::numeric_limits<float>::infinity(), -3.0f, -0.0f, 0.0f, 1.0f,
                          2.5f, std::numeric_limits<float>::infinity(), std::nanf("")};
    for (float a : vals)
        for (float b : vals) {
            const uint32_t ia = 7u, ib = 11u;
            const uint64_t ka = head_key64(a, ia), kb = head_key64(b, ib);
            const bool want = head_wins(a, ia, b, ib);
            CHECK((ka > kb) == want);
            CHECK((ka == kb) == false);  // distinct ids always produce distinct keys
        }
    CHECK(head_key64(std::nanf(""), 1u) < head_key64(-std::numeric_limits<float>::infinity(), 2u));
    CHECK(head_key64(-0.0f, 4u) > head_key64(0.0f, 5u));  // equal value -> smaller id has larger key

    // Full TP=3 head geometry: Q2 shard image ~65.8 MiB/rank (43104 * 1600 B + 16 B guard).
    const uint64_t rows = 43104u, dim = 5120u;
    const uint64_t bytes = vegajet::ds41_dspark_q2::head_q2_image_bytes(rows, dim);
    CHECK(bytes == rows * 1600ull + 16ull);
    CHECK(bytes > 65ull * 1024ull * 1024ull && bytes < 66ull * 1024ull * 1024ull);
    std::printf("[PASS] 208/192 B screen/rescore ABIs, tropical key64 and 43104x5120 Q2 shard = %llu B (~%.1f MiB/rank)\n",
                static_cast<unsigned long long>(bytes), double(bytes) / (1024.0 * 1024.0));
}

void test_weight_traffic() {
    const uint64_t rows = 129280u, dim = 5120u, topk = 256u;
    const uint64_t q2_row = dim / 32u * 8u + dim / 64u * 4u;   // 1600 B (2-bit + FP16 g64 meta)
    const uint64_t w4_row = dim / 2u + dim / 32u * 2u;         // 2880 B (nibble + FP16 g32 scale)
    CHECK(q2_row == 1600u && w4_row == 2880u);
    const uint64_t exact_per_pos = rows * w4_row;
    const uint64_t two_stage_per_pos = rows * q2_row + topk * w4_row;
    const double cut = double(exact_per_pos) / double(two_stage_per_pos);
    // Stage 1 streams 2-bit weights (~1.78x smaller) and stage 2 touches only 256/129280 = 0.198%
    // of the exact rows: ~1.79x (~2x) less LM-head weight traffic for every position (M=1 and M=4..6).
    CHECK(cut >= 1.75 && cut <= 2.05);
    CHECK(100.0 * double(topk) / double(rows) < 0.25);  // ~0.2% of vocab re-scored
    std::printf("[PASS] LM-head weight traffic: full W4 %llu B vs two-stage %llu B per position = %.2fx cut "
                "(Q2 screen %llu B + %llu exact rows %llu B = %.3f%% of vocab re-scored)\n",
                static_cast<unsigned long long>(exact_per_pos),
                static_cast<unsigned long long>(two_stage_per_pos), cut,
                static_cast<unsigned long long>(rows * q2_row),
                static_cast<unsigned long long>(topk),
                static_cast<unsigned long long>(topk * w4_row),
                100.0 * double(topk) / double(rows));
}

struct Planted { int m = -1; int j = -1; };

void test_100pct_top1_top64_parity() {
    constexpr uint32_t kRanks = 3u;
    constexpr uint32_t kRowsPerRank = 768u;
    constexpr uint32_t kTotalRows = kRanks * kRowsPerRank;   // 2304
    constexpr uint32_t kDim = 512u;
    constexpr uint32_t kTopK = 256u;
    constexpr uint32_t kTopN = 64u;
    constexpr uint32_t kMaxM = 6u;
    constexpr uint32_t kTrials = 8u;                         // 4 linear-skew + 4 exponential-skew distributions
    uint64_t total_pos = 0, top1_ok = 0, top64_ok = 0, top64_rows_ok = 0;

    for (uint32_t trial = 0; trial < kTrials; ++trial) {
        Rng rng(0x5C2E0000u + trial * 7919u);
        const bool exp_skew = (trial & 1u) != 0u;
        // Hidden rows [6][dim]: skewed spectrum plus sparse large coordinates, gamma positive.
        std::vector<float> x(static_cast<size_t>(kMaxM) * kDim), gamma(kDim);
        std::vector<std::vector<float>> xdir(kMaxM, std::vector<float>(kDim));
        for (float& g : gamma) g = 0.6f + 0.4f * std::fabs(rng.normal(1.0f));
        for (uint32_t m = 0; m < kMaxM; ++m) {
            double n2 = 0.0;
            for (uint32_t c = 0; c < kDim; ++c) {
                float v = rng.normal(1.0f);
                if ((c + m * 17u) % 37u == 0u) v *= 3.5f;   // skew kurtosis / outlier channels
                x[size_t(m) * kDim + c] = v;
                n2 += double(v) * double(v);
            }
            const double inv = 1.0 / std::sqrt(n2);
            for (uint32_t c = 0; c < kDim; ++c)
                xdir[m][c] = static_cast<float>(double(x[size_t(m) * kDim + c]) * inv);
        }
        // Planted rows: 64 top candidates per position, distributed across all three TP shards.
        std::vector<Planted> plant(kTotalRows);
        std::vector<float> W(static_cast<size_t>(kTotalRows) * kDim);
        for (uint32_t r = 0; r < kTotalRows; ++r) {
            const float row_scale = 0.10f + 0.08f * std::fabs(rng.normal(1.0f));
            for (uint32_t c = 0; c < kDim; ++c)
                W[size_t(r) * kDim + c] = rng.normal(row_scale);
        }
        for (uint32_t m = 0; m < kMaxM; ++m)
            for (uint32_t j = 0; j < kTopN; ++j) {
                const uint32_t rank = j % kRanks;
                const uint32_t local = (m * kTopN + j) / kRanks;
                const uint32_t id = rank * kRowsPerRank + local;
                plant[id] = {int(m), int(j)};
                const float amp = exp_skew
                    ? 1.45f + 3.2f * std::exp(-float(j) / 11.0f)
                    : 2.00f + 1.30f * (1.0f - float(j) / float(kTopN - 1u));
                for (uint32_t c = 0; c < kDim; ++c) {
                    float& w = W[size_t(id) * kDim + c];
                    w = 0.55f * w + amp * xdir[m][c] + rng.normal(0.035f);
                }
            }

        // Production images per rank shard: Q2 screen image + exact W4/FP16 head image.
        std::vector<PackedVjSub4> q2(kRanks);
        std::vector<PackedVjQ4Dot8> w4(kRanks);
        for (uint32_t r = 0; r < kRanks; ++r) {
            const float* ws = W.data() + size_t(r) * kRowsPerRank * kDim;
            q2[r] = vegajet::quant::pack_f32_to_vj_sub4(ws, kRowsPerRank, kDim, NativeFormat::VJ_Q2_DOT8, 64u);
            w4[r] = vegajet::quant::pack_f32_to_vj_q4_dot8(ws, kRowsPerRank, kDim);
            CHECK(q2[r].qs.size() == size_t(kRowsPerRank) * (kDim / 32u) * 2u + 4u);
            CHECK(q2[r].dm.size() == size_t(kRowsPerRank) * (kDim / 64u));
        }

        // Exact canonical Q8_1 activation per position (one per m, shared by every rank).
        std::vector<std::vector<int8_t>> q8(kMaxM, std::vector<int8_t>(8192));
        std::vector<std::vector<float>> xd(kMaxM, std::vector<float>(256));
        for (uint32_t m = 0; m < kMaxM; ++m) {
            HeadArgs aa{};
            aa.x = reinterpret_cast<uint64_t>(x.data() + size_t(m) * kDim);
            aa.gamma = reinterpret_cast<uint64_t>(gamma.data());
            aa.dim = kDim; aa.eps = 1e-20f;
            vjds41headrescore::head_rescore_cpu_activation(aa, q8[m].data(), xd[m].data());
        }

        for (uint32_t M : {1u, 4u, 5u, 6u}) {
            for (uint32_t m = 0; m < M; ++m) {
                // ---- Stage 1: screen each rank's shard, merge local top-256 -> global top-256 ----
                std::vector<float> all_v;
                std::vector<uint32_t> all_i;
                all_v.reserve(kRanks * kTopK);
                all_i.reserve(kRanks * kTopK);
                std::vector<float> logits(kRowsPerRank);
                std::vector<float> lv(kTopK);
                std::vector<uint32_t> li(kTopK);
                for (uint32_t r = 0; r < kRanks; ++r) {
                    HeadArgs a2{};
                    a2.x = reinterpret_cast<uint64_t>(x.data());  // base [M][dim]; position m selected below
                    a2.gamma = reinterpret_cast<uint64_t>(gamma.data());
                    a2.w = reinterpret_cast<uint64_t>(q2[r].qs.data());
                    a2.ws = reinterpret_cast<uint64_t>(q2[r].dm.data());
                    a2.rows = kRowsPerRank; a2.row0 = r * kRowsPerRank;
                    a2.dim = kDim; a2.eps = 1e-20f;
                    head_cpu_screen_local_top(a2, m, kTopK, logits.data(), lv.data(), li.data());
                    for (uint32_t j = 0; j < kTopK; ++j) {
                        all_v.push_back(lv[j]);
                        all_i.push_back(li[j]);
                    }
                }
                std::vector<float> cand_v(kTopK);
                std::vector<uint32_t> cand_i(kTopK);
                head_cpu_select_top_pairs(all_v.data(), all_i.data(), static_cast<uint32_t>(all_v.size()),
                                          kTopK, cand_v.data(), cand_i.data());

                // ---- Stage 2: exact VJ_Q4_DOT8/FP16 rescore of ONLY those 256 rows ----
                std::vector<float> rv(kTopK);
                std::vector<uint32_t> ri(kTopK);
                for (uint32_t j = 0; j < kTopK; ++j) {
                    const uint32_t id = cand_i[j];
                    const uint32_t r = id / kRowsPerRank;
                    const uint32_t local = id - r * kRowsPerRank;
                    HeadArgs a4{};
                    a4.w = reinterpret_cast<uint64_t>(w4[r].qs.data());
                    a4.ws = reinterpret_cast<uint64_t>(w4[r].ds.data());
                    a4.rows = kRowsPerRank; a4.row0 = r * kRowsPerRank;
                    a4.dim = kDim; a4.eps = 1e-20f;
                    rv[j] = vjds41headrescore::head_rescore_cpu_row(a4, q8[m].data(), xd[m].data(), local);
                    ri[j] = id;
                }
                std::vector<float> got_v(kTopN), ref_v(kTopN);
                std::vector<uint32_t> got_i(kTopN), ref_i(kTopN);
                head_cpu_select_top_pairs(rv.data(), ri.data(), kTopK, kTopN, got_v.data(), got_i.data());

                // ---- Full exact W4/FP16 head reference over every vocabulary row ----
                std::vector<float> full_scores(kTotalRows);
                for (uint32_t r = 0; r < kRanks; ++r) {
                    HeadArgs a4{};
                    a4.w = reinterpret_cast<uint64_t>(w4[r].qs.data());
                    a4.ws = reinterpret_cast<uint64_t>(w4[r].ds.data());
                    a4.rows = kRowsPerRank; a4.row0 = r * kRowsPerRank;
                    a4.dim = kDim; a4.eps = 1e-20f;
                    for (uint32_t local = 0; local < kRowsPerRank; ++local)
                        full_scores[r * kRowsPerRank + local] =
                            vjds41headrescore::head_rescore_cpu_row(a4, q8[m].data(), xd[m].data(), local);
                }
                head_cpu_select_top_rows(full_scores.data(), kTotalRows, 0u, kTopN, ref_v.data(), ref_i.data());

                ++total_pos;
                bool ok64 = true;
                for (uint32_t j = 0; j < kTopN; ++j) {
                    if (got_i[j] != ref_i[j]) { ok64 = false; break; }
                    // The exact W4/FP16 row arithmetic must also match bit-for-bit.
                    if (j < kTopN && f32_bits(got_v[j]) != f32_bits(ref_v[j])) { ok64 = false; break; }
                }
                if (got_i[0] == ref_i[0] && f32_bits(got_v[0]) == f32_bits(ref_v[0])) ++top1_ok;
                if (ok64) { ++top64_ok; top64_rows_ok += kTopN; }
                // Candidate list must contain the entire exact top-64 for this position.
                for (uint32_t j = 0; j < kTopN; ++j) {
                    bool found = false;
                    for (uint32_t c = 0; c < kTopK; ++c)
                        if (ri[c] == ref_i[j]) { found = true; break; }
                    CHECK(found);
                }
            }
        }
    }
    CHECK(total_pos == kTrials * (1u + 4u + 5u + 6u));
    CHECK(top1_ok == total_pos);
    CHECK(top64_ok == total_pos);
    CHECK(top64_rows_ok == total_pos * kTopN);
    std::printf("[PASS] two-stage screen+rescore parity: M=1,4,5,6 x %u skewed distributions = %llu positions, "
                "top-1 %.1f%% (%llu/%llu) and top-64 %.1f%% (%llu/%llu positions, %llu rows) exact W4/FP16 match\n",
                kTrials, static_cast<unsigned long long>(total_pos),
                100.0 * double(top1_ok) / double(total_pos),
                static_cast<unsigned long long>(top1_ok), static_cast<unsigned long long>(total_pos),
                100.0 * double(top64_ok) / double(total_pos),
                static_cast<unsigned long long>(top64_ok), static_cast<unsigned long long>(total_pos),
                static_cast<unsigned long long>(top64_rows_ok));
}

void test_edge_cases_absorbed_empty_shard_and_ties() {
    // 1. Absorbed output norm (gamma == nullptr) parity for M=1 and M=4..6 + empty-shard rescore (ranks 0 & 1 own 0 of top-256).
    constexpr uint32_t kRanks = 3u, kRowsPerRank = 512u, kTotalRows = kRanks * kRowsPerRank;
    constexpr uint32_t kDim = 256u, kTopK = 256u, kMaxM = 6u;
    Rng rng(0xAB504B01u);
    std::vector<float> x(size_t(kMaxM) * kDim), W(size_t(kTotalRows) * kDim);
    for (uint32_t m = 0u; m < kMaxM; ++m)
        for (uint32_t c = 0u; c < kDim; ++c)
            x[size_t(m) * kDim + c] = (c < 32u) ? 2.0f : rng.normal(1.0f);
    for (uint32_t r = 0u; r < kTotalRows; ++r)
        for (uint32_t c = 0u; c < kDim; ++c)
            W[size_t(r) * kDim + c] = (c < 32u) ? ((r < 2u * kRowsPerRank) ? -2.0f : 0.5f) : rng.normal(0.05f);
    for (uint32_t m = 0u; m < kMaxM; ++m)
        for (uint32_t j = 0u; j < 42u; ++j) {
            const uint32_t id = 2u * kRowsPerRank + m * 42u + j;
            const float amp = 2.0f + 1.0f * (1.0f - float(j) / 42.0f);
            for (uint32_t c = 0u; c < kDim; ++c)
                W[size_t(id) * kDim + c] = amp * x[size_t(m) * kDim + c] + rng.normal(0.02f);
        }
    std::vector<PackedVjSub4> q2(kRanks);
    std::vector<PackedVjQ4Dot8> w4(kRanks);
    for (uint32_t r = 0u; r < kRanks; ++r) {
        const float* ws = W.data() + size_t(r) * kRowsPerRank * kDim;
        q2[r] = vegajet::quant::pack_f32_to_vj_sub4(ws, kRowsPerRank, kDim, NativeFormat::VJ_Q2_DOT8, 64u);
        w4[r] = vegajet::quant::pack_f32_to_vj_q4_dot8(ws, kRowsPerRank, kDim);
    }
    for (uint32_t M : {1u, 4u, 6u}) {
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<float> all_v;
            std::vector<uint32_t> all_i;
            std::vector<float> logits(kRowsPerRank), lv(kTopK);
            std::vector<uint32_t> li(kTopK);
            for (uint32_t r = 0u; r < kRanks; ++r) {
                HeadArgs a2{};
                a2.x = reinterpret_cast<uint64_t>(x.data());
                a2.gamma = 0ull;  // absorbed norm path
                a2.w = reinterpret_cast<uint64_t>(q2[r].qs.data());
                a2.ws = reinterpret_cast<uint64_t>(q2[r].dm.data());
                a2.rows = kRowsPerRank; a2.row0 = r * kRowsPerRank;
                a2.dim = kDim; a2.eps = 1e-20f;
                head_cpu_screen_local_top(a2, m, kTopK, logits.data(), lv.data(), li.data());
                all_v.insert(all_v.end(), lv.begin(), lv.end());
                all_i.insert(all_i.end(), li.begin(), li.end());
            }
            std::vector<float> cand_v(kTopK), q8d(256);
            std::vector<uint32_t> cand_i(kTopK);
            std::vector<int8_t> q8(8192);
            head_cpu_select_top_pairs(all_v.data(), all_i.data(), static_cast<uint32_t>(all_v.size()),
                                      kTopK, cand_v.data(), cand_i.data());
            HeadArgs aa{};
            aa.x = reinterpret_cast<uint64_t>(x.data() + size_t(m) * kDim);
            aa.gamma = 0ull;
            aa.dim = kDim; aa.eps = 1e-20f;
            vjds41headrescore::head_rescore_cpu_activation(aa, q8.data(), q8d.data());

            // Simulate rank-local rescore with empty-shard NaN seed so empty ranks (0 hits) lose cleanly.
            float best_v = vjds41head::as_f32(0x7fc00000u);
            uint32_t best_i = 0xffffffffu;
            for (uint32_t r = 0u; r < kRanks; ++r) {
                float rv_shard = vjds41head::as_f32(0x7fc00000u);
                uint32_t ri_shard = 0xffffffffu;
                for (uint32_t j = 0u; j < kTopK; ++j) {
                    const uint32_t id = cand_i[j];
                    const uint32_t loc = id - r * kRowsPerRank;
                    if (id >= r * kRowsPerRank && loc < kRowsPerRank) {
                        HeadArgs a4{};
                        a4.w = reinterpret_cast<uint64_t>(w4[r].qs.data());
                        a4.ws = reinterpret_cast<uint64_t>(w4[r].ds.data());
                        a4.rows = kRowsPerRank; a4.row0 = r * kRowsPerRank;
                        a4.dim = kDim; a4.eps = 1e-20f;
                        const float s = vjds41headrescore::head_rescore_cpu_row(a4, q8.data(), q8d.data(), loc);
                        vjds41head::head_merge(rv_shard, ri_shard, s, id);
                    }
                }
                vjds41head::head_merge(best_v, best_i, rv_shard, ri_shard);
            }
            float ref_v = vjds41head::as_f32(0x7fc00000u);
            uint32_t ref_i = 0xffffffffu;
            for (uint32_t r = 0u; r < kRanks; ++r)
                for (uint32_t loc = 0u; loc < kRowsPerRank; ++loc) {
                    HeadArgs a4{};
                    a4.w = reinterpret_cast<uint64_t>(w4[r].qs.data());
                    a4.ws = reinterpret_cast<uint64_t>(w4[r].ds.data());
                    a4.rows = kRowsPerRank; a4.row0 = r * kRowsPerRank;
                    a4.dim = kDim; a4.eps = 1e-20f;
                    const float s = vjds41headrescore::head_rescore_cpu_row(a4, q8.data(), q8d.data(), loc);
                    vjds41head::head_merge(ref_v, ref_i, s, r * kRowsPerRank + loc);
                }
            CHECK(best_i == ref_i && f32_bits(best_v) == f32_bits(ref_v));
            CHECK(best_i >= 2u * kRowsPerRank);  // rank 0/1 empty shards lost properly
        }
    }

    // 2. Tropical tie-breaking & empty-shard merge when rank 1 & 2 tie at -inf or NaN and rank 0 is empty.
    {
        float rv0 = vjds41head::as_f32(0x7fc00000u), rv1 = -INFINITY, rv2 = -INFINITY;
        uint32_t ri0 = 0xffffffffu, ri1 = 43104u + 77u, ri2 = 86208u + 12u;
        float gv = vjds41head::as_f32(0x7fc00000u);
        uint32_t gi = 0xffffffffu;
        vjds41head::head_merge(gv, gi, rv0, ri0);
        vjds41head::head_merge(gv, gi, rv1, ri1);
        vjds41head::head_merge(gv, gi, rv2, ri2);
        CHECK(gi == ri1 && f32_bits(gv) == f32_bits(-INFINITY));  // empty rank 0 does not steal tie from rank 1
    }
    std::puts("[PASS] absorbed norm (gamma=0), empty-shard rescore, and cross-rank tropical tie-breaks");
}

}  // namespace

int main() {
    test_abi_key_and_geometry();
    test_weight_traffic();
    test_100pct_top1_top64_parity();
    test_edge_cases_absorbed_empty_shard_and_ties();
    if (fails) { std::printf("test_ds41_head_q2_screen_cpu: %d FAIL\n", fails); return 1; }
    std::puts("test_ds41_head_q2_screen_cpu: PASS");
    return 0;
}
