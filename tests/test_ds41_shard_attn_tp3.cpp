// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU proof of VJ_DS41_SHARD_ATTN_TP3=1 (no device, no gpuq):
//   1. The ceil/floor head partition covers every head exactly once in order with no gap or overlap
//      (64 heads -> 22/21/21, 128 -> 43/43/42), and the touched wo_a group span of each rank is contiguous.
//   2. TP=3 numerical parity of the sharded attention trunk versus the replicated full-head reference:
//      wq_b rows -> forward RoPE tail -> csa_attn head loop (real kernel CPU replay) -> group-sliced wo_a
//      (real native-FP8 olora kernel host build) -> matching wo_b K block sum == full wq_b -> RoPE ->
//      csa_attn -> wo_a -> wo_b. Local wq_b / RoPE / csa_attn head rows are bit-identical to the full
//      reference; the summed wo_a/wo_b output has relL2 < 1e-6.
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"

#include "core/ds41_shard_attn_tp3.hpp"
#include "core/vm_lower_ds41.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

// Same scalar reduction order for the full and per-head-shard wq_b matvec so the local head rows match bit for bit.
float dot_row(const float* wrow, const float* x, uint32_t cols) {
    float a = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) a += wrow[c] * x[c];
    return a;
}

void write_bf16_row_as_f32(std::vector<uint16_t>& out, size_t row, const uint16_t* src, uint32_t dim) {
    std::memcpy(out.data() + row * dim, src, dim * sizeof(uint16_t));
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);

    // ---- 1. partition geometry ---------------------------------------------------------------------------------
    {
        const auto s64 = shard_attn_tp3::head_slices(64, 3);
        CHECK(s64.size() == 3 && s64[0].begin == 0 && s64[0].end == 22 &&
              s64[1].begin == 22 && s64[1].end == 43 && s64[2].begin == 43 && s64[2].end == 64);
        CHECK(shard_attn_tp3::partition_covers(64, 3));
        const auto s128 = shard_attn_tp3::head_slices(128, 3);
        CHECK(s128.size() == 3 && s128[0].size() == 43 && s128[1].size() == 43 && s128[2].size() == 42);
        CHECK(shard_attn_tp3::partition_covers(128, 3));
        for (uint32_t n : {2u, 3u, 7u, 8u, 16u, 32u, 64u, 128u})
            CHECK(shard_attn_tp3::partition_covers(n, 3));
        // No overlap and no gap: every head maps to exactly one rank.
        std::vector<int> owner(64, 0);
        for (uint32_t r = 0; r < 3; ++r)
            for (uint32_t h = s64[r].begin; h < s64[r].end; ++h) ++owner[h];
        for (uint32_t h = 0; h < 64; ++h) CHECK(owner[h] == 1);
        // The contiguous head span touches 3 / 4 / 3 contiguous groups of 8 heads; every group is touched by >= 1 rank.
        std::vector<int> gowner(8, 0);
        const uint32_t want_g[3][2] = {{0, 3}, {2, 6}, {5, 8}};
        for (uint32_t r = 0; r < 3; ++r) {
            const auto gs = shard_attn_tp3::groups_touched(8, 64, s64[r]);
            CHECK(gs.begin == want_g[r][0] && gs.end == want_g[r][1] && gs.size() == want_g[r][1] - want_g[r][0]);
            for (uint32_t g = gs.begin; g < gs.end; ++g) ++gowner[g];
        }
        for (uint32_t g = 0; g < 8; ++g) CHECK(gowner[g] >= 1);
        CHECK(gowner[2] == 2 && gowner[5] == 2);  // boundary groups shared by adjacent ranks sum their local-head partials
        CHECK(shard_attn_tp3::eligible(64, 512, 8, 1024, 3));
        CHECK(!shard_attn_tp3::eligible(64, 512, 8, 1024, 1));
        // Toggle parser: default off, explicit 1 arms it.
        auto get_on = [](const char*) -> const char* { return "1"; };
        auto get_off = [](const char*) -> const char* { return nullptr; };
        CHECK(shard_attn_tp3::env_on(get_on) && !shard_attn_tp3::env_on(get_off));
    }

    // ---- 1b. Role classification + 40L Recipe D TP=3 row geometry ------------------------------------------------
    {
        // Main blk.<L>.attn_q_b.weight is head-sharded; blk.<L>.indexer.attn_q_b.weight shares the suffix but is
        // replicated and must never receive the head/group shard ranges (its rows are 32 * 128 = 4096, cols 1280).
        CHECK(shard_attn_tp3::is_main_attn_tensor("blk.2.attn_q_b.weight", "attn_q_b.weight"));
        CHECK(shard_attn_tp3::is_main_attn_tensor("/attn_q_b.weight", "attn_q_b.weight"));
        CHECK(!shard_attn_tp3::is_main_attn_tensor("blk.2.indexer.attn_q_b.weight", "attn_q_b.weight"));
        CHECK(!shard_attn_tp3::is_main_attn_tensor("blk.0.indexer.attn_q_b.weight", "attn_q_b.weight"));
        CHECK(!shard_attn_tp3::is_main_attn_tensor("blk.2.attn_q_b.weight", "attn_o_b.weight"));
        CHECK(shard_attn_tp3::is_main_attn_tensor("blk.2.attn_o_a.weight", "attn_o_a.weight"));
        CHECK(shard_attn_tp3::is_main_attn_tensor("blk.2.attn_o_b.weight", "attn_o_b.weight"));

        // Recipe D 40L geometry: 64 heads x 512 head_dim, 8 groups x 1024 o_lora.
        constexpr uint32_t kHeads = 64, kHeadDim = 512, kGroups = 8, kR = 1024;
        CHECK(shard_attn_tp3::eligible(kHeads, kHeadDim, kGroups, kR, 3));
        const uint64_t wq_rows = uint64_t(kHeads) * kHeadDim;       // 32768 rows in blk.L.attn_q_b.weight
        const uint64_t idx_rows = uint64_t(32) * 128;               // 4096 rows in blk.2.indexer.attn_q_b.weight
        const uint64_t idx_cols = 1280;
        const auto s64 = shard_attn_tp3::head_slices(kHeads, 3);
        const uint64_t want_begin[3] = {0, 22ull * kHeadDim, 43ull * kHeadDim};
        const uint64_t want_end[3] = {22ull * kHeadDim, 43ull * kHeadDim, wq_rows};
        uint64_t covered = 0;
        for (uint32_t r = 0; r < 3; ++r) {
            const uint64_t r0 = uint64_t(s64[r].begin) * kHeadDim;
            const uint64_t r1 = uint64_t(s64[r].end) * kHeadDim;
            CHECK(r0 == want_begin[r] && r1 == want_end[r]);
            CHECK(r0 < r1 && r1 <= wq_rows);                       // main attn_q_b slice fits its expert slab
            CHECK(r1 - r0 == uint64_t(s64[r].size()) * kHeadDim);
            CHECK((r1 - r0) % 32 == 0);                            // whole 32-row FP8/W4 scale blocks
            covered += r1 - r0;
        }
        CHECK(covered == wq_rows);                                 // 22/21/21 heads cover all 64 exactly once
        // The indexer attn_q_b is replicated whole per rank: row range [0, 4096), 1280 cols (r1 <= per).
        for (uint32_t r = 0; r < 3; ++r) {
            const uint64_t r0 = 0, r1 = idx_rows, per = idx_rows;
            CHECK(r0 < r1 && r1 <= per && idx_cols == 1280);
        }
    }

    // ---- 2. CPU parity along the sharded attention trunk -------------------------------------------------------
    constexpr uint32_t kHeads = 64, kHeadDim = 512, kRope = 64, kQLora = 1280;
    constexpr uint32_t kGroups = 8, kR = 32, kDg = kHeads * kHeadDim / kGroups;  // R small for fast host replay
    constexpr uint32_t kOut = 8;  // wo_b output rows under test (the sharding is independent of d_model)
    constexpr uint32_t kPos = 5, kRatio = 2, kWinSlots = 128, kSelN = 512;
    const int32_t rope_sign = 1;

    std::mt19937 rng(0x5A4D14u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> ucode(0, 255);

    // q (q-LoRA input, Q8-ish scale-free fp32 vector) and the full replicated wq_b [64*512][1280]
    std::vector<float> q(kQLora);
    for (float& v : q) v = nd(rng) * 0.5f;
    const uint64_t wq_rows = uint64_t(kHeads) * kHeadDim;
    std::vector<float> wq_b(wq_rows * kQLora);
    for (float& v : wq_b) v = nd(rng) * 0.02f;

    // Full reference wq_b: qh [64][512] fp32
    std::vector<float> qh_full(wq_rows, 0.0f);
    for (uint64_t r = 0; r < wq_rows; ++r)
        qh_full[r] = dot_row(&wq_b[r * kQLora], q.data(), kQLora);

    // Forward RoPE tail table and full rotated qh
    std::vector<float> rope_tab(32);
    for (uint32_t p = 0; p < 32; ++p) rope_tab[p] = std::pow(10000.0f, -float(2u * p) / 64.0f);
    std::vector<float> qh_full_rot = qh_full;
    CHECK(vj_ds41_cpu_rope_tail(qh_full_rot.data(), kHeads, kHeadDim, kPos, rope_tab.data(), rope_sign) == 0);

    // Shared CSA attention state: window ring (128 x 528 B), compressed rows (4 x 288 B), selection, sinks, table.
    std::vector<uint8_t> win(size_t(kWinSlots) * 528);
    for (uint32_t s = 0; s < kWinSlots; ++s) {
        std::vector<float> row(kHeadDim);
        for (float& v : row) v = nd(rng) * 0.3f;
        vj_csa::window_encode_row(row.data(), win.data() + size_t(s) * 528, kHeadDim);
    }
    constexpr uint32_t kCmpRows = 4;
    std::vector<uint8_t> cmp(size_t(kCmpRows) * 288);
    for (uint32_t r = 0; r < kCmpRows; ++r) {
        std::vector<float> row(kHeadDim);
        for (float& v : row) v = nd(rng) * 0.3f;
        vj_csa::fp4_e4m3_pack_row(row.data(), cmp.data() + size_t(r) * 288, kHeadDim);
    }
    std::vector<int32_t> sel(kSelN, -1);
    sel[0] = 0; sel[1] = 1;
    std::vector<float> sink(kHeads);
    for (float& v : sink) v = nd(rng) * 0.2f;

    auto make_args = [&](std::vector<float>& qh, std::vector<uint16_t>& oq, uint32_t head0, uint32_t lh, uint32_t* status) {
        vjds41spec::MlaLatentArgs a{};
        a.qh = reinterpret_cast<uint64_t>(qh.data());
        a.win = reinterpret_cast<uint64_t>(win.data());
        a.cmp = reinterpret_cast<uint64_t>(cmp.data());
        a.sel = reinterpret_cast<uint64_t>(sel.data());
        a.sink = reinterpret_cast<uint64_t>(sink.data());
        a.rope = reinterpret_cast<uint64_t>(rope_tab.data());
        a.oq = reinterpret_cast<uint64_t>(oq.data());
        a.status = reinterpret_cast<uint64_t>(status);
        a.pos = kPos; a.heads = kHeads; a.lat = kHeadDim; a.rope_dim = kRope;
        a.win_slots = kWinSlots; a.n_sel = kSelN;
        a.win_stride = 528; a.cmp_stride = 288;
        a.src_layer = 0; a.cmp_visible = 0;
        a.softmax_scale = 0.04419417382415922f;
        a.flags = vjds41spec::kMlaFlagBf16Out;
        if (head0 != 0 || lh != kHeads)
            a.flags |= (head0 << vjds41spec::kMlaHead0Shift) | (lh << vjds41spec::kMlaHeadsShift);
        a.window = 128; a.pad = kRatio;
        return a;
    };

    // Full-head CSA attention reference
    std::vector<uint16_t> ob_full(kHeads * kHeadDim, 0);
    uint32_t st_full = 0;
    {
        auto a = make_args(qh_full_rot, ob_full, 0, kHeads, &st_full);
        CHECK(vj_ds41_cpu_csa_attn(a) == 0 && st_full == 0);
    }

    // Replicated native-FP8 wo_a image [groups * R][dg] codes ++ UE8M0 grid
    const uint64_t woa_rows = uint64_t(kGroups) * kR;
    const uint32_t sc_cols = kDg / 32;
    std::vector<uint8_t> woa_codes(woa_rows * kDg), woa_grid((woa_rows / 32) * sc_cols);
    for (auto& c : woa_codes) { c = static_cast<uint8_t>(ucode(rng)); if ((c & 0x7f) == 0x7f) c &= 0x7e; }
    for (auto& g : woa_grid) g = static_cast<uint8_t>(118 + int(rng() % 12));
    std::vector<uint8_t> woa_img(woa_codes);
    woa_img.insert(woa_img.end(), woa_grid.begin(), woa_grid.end());

    // Reference full wo_a -> wo_b
    const uint32_t flags = vjdelta::kFlagQuantAct | vjdelta::kFlagOutF32;
    std::vector<float> oa_full(size_t(kGroups) * kR, 0.f);
    CHECK(vj_olora_wo_a_fp8_launch(ob_full.data(), woa_img.data(), oa_full.data(), 1u, kGroups, kR, kDg,
                                   kGroups * kDg, kGroups * kR, flags, nullptr) == 0);
    std::vector<float> wob(size_t(kOut) * woa_rows);
    for (float& v : wob) v = nd(rng) * 0.05f;
    std::vector<double> y_ref(size_t(kOut), 0.0);
    for (uint32_t n = 0; n < kOut; ++n)
        for (uint64_t k = 0; k < woa_rows; ++k)
            y_ref[n] += double(wob[size_t(n) * woa_rows + k]) * double(oa_full[size_t(k)]);

    // TP=3 sharded attention: wq_b head rows -> local RoPE -> local csa_attn -> touched-group wo_a -> matching wo_b K block
    std::vector<double> y_sum(size_t(kOut), 0.0);
    uint32_t covered_heads = 0;
    for (uint32_t rk = 0; rk < 3; ++rk) {
        const auto hs = shard_attn_tp3::head_slice(kHeads, 3, rk);
        const auto gs = shard_attn_tp3::groups_touched(kGroups, kHeads, hs);
        CHECK(hs.size() > 0 && gs.size() > 0);
        covered_heads += hs.size();

        // wq_b: only this rank's head rows; identical reduction to the full reference
        std::vector<float> qh_local(size_t(hs.size()) * kHeadDim);
        for (uint32_t l = 0; l < hs.size(); ++l) {
            const uint32_t h = hs.begin + l;
            for (uint32_t d = 0; d < kHeadDim; ++d) {
                const uint64_t row = uint64_t(h) * kHeadDim + d;
                qh_local[size_t(l) * kHeadDim + d] = dot_row(&wq_b[row * kQLora], q.data(), kQLora);
            }
        }
        // bit-exact vs the matching full rows
        CHECK(std::memcmp(qh_local.data(), qh_full.data() + size_t(hs.begin) * kHeadDim,
                          qh_local.size() * sizeof(float)) == 0);

        // Local RoPE tail over the local head rows; bit-exact vs the matching full rotated rows
        std::vector<float> qh_local_rot = qh_local;
        CHECK(vj_ds41_cpu_rope_tail(qh_local_rot.data(), hs.size(), kHeadDim, kPos, rope_tab.data(), rope_sign) == 0);
        CHECK(std::memcmp(qh_local_rot.data(), qh_full_rot.data() + size_t(hs.begin) * kHeadDim,
                          qh_local_rot.size() * sizeof(float)) == 0);

        // Local csa_attn head loop into the full [64][512] BF16 ob layout (foreign heads zero)
        std::vector<uint16_t> ob_rank(kHeads * kHeadDim, 0xdead);
        uint32_t st_rank = 0;
        {
            auto a = make_args(qh_local_rot, ob_rank, hs.begin, hs.size(), &st_rank);
            CHECK(vj_ds41_cpu_csa_attn(a) == 0 && st_rank == 0);
        }
        for (uint32_t h = 0; h < kHeads; ++h) {
            const uint8_t* got = reinterpret_cast<const uint8_t*>(&ob_rank[size_t(h) * kHeadDim]);
            if (h >= hs.begin && h < hs.end) {
                const uint8_t* ref = reinterpret_cast<const uint8_t*>(&ob_full[size_t(h) * kHeadDim]);
                CHECK(std::memcmp(got, ref, kHeadDim * sizeof(uint16_t)) == 0);
            } else {
                bool zero = true;
                for (uint32_t d = 0; d < kHeadDim; ++d) zero = zero && ob_rank[size_t(h) * kHeadDim + d] == 0;
                CHECK(zero);
            }
        }

        // This rank's touched wo_a group block [gs.begin, gs.end): rows sliced from the full image
        const uint32_t glocal = gs.size();
        std::vector<uint8_t> rc, rg;
        for (uint32_t g = gs.begin; g < gs.end; ++g) {
            const uint64_t rb = uint64_t(g) * kR;
            rc.insert(rc.end(), woa_codes.begin() + ptrdiff_t(rb * kDg), woa_codes.begin() + ptrdiff_t((rb + kR) * kDg));
            rg.insert(rg.end(), woa_grid.begin() + ptrdiff_t((rb / 32) * sc_cols),
                      woa_grid.begin() + ptrdiff_t(((rb + kR) / 32) * sc_cols));
        }
        std::vector<uint8_t> rimg(rc);
        rimg.insert(rimg.end(), rg.begin(), rg.end());
        CHECK(rimg.size() == uint64_t(glocal) * kR * kDg + uint64_t(glocal) * kR / 32 * sc_cols);
        std::vector<float> oa_rank(size_t(glocal) * kR, 0.f);
        const uint16_t* ob_ptr = ob_rank.data() + size_t(gs.begin) * kDg;
        CHECK(vj_olora_wo_a_fp8_launch(ob_ptr, rimg.data(), oa_rank.data(), 1u, glocal, kR, kDg,
                                       kGroups * kDg, glocal * kR, flags, nullptr) == 0);

        // Matching wo_b K block [gs.begin*R, gs.end*R) of the full replicated wo_b weight
        const uint64_t k0 = uint64_t(gs.begin) * kR, K_l = uint64_t(glocal) * kR;
        for (uint32_t n = 0; n < kOut; ++n)
            for (uint64_t k = 0; k < K_l; ++k)
                y_sum[n] += double(wob[size_t(n) * woa_rows + k0 + k]) * double(oa_rank[size_t(k)]);
        std::printf("rank %u: heads [%u,%u) (%u), groups [%u,%u) (%u), wo_a image %zu B, wo_b K cols %llu\n",
                    rk, hs.begin, hs.end, hs.size(), gs.begin, gs.end, glocal, rimg.size(),
                    (unsigned long long)K_l);
    }
    CHECK(covered_heads == kHeads);

    double num = 0.0, den = 0.0;
    for (uint32_t n = 0; n < kOut; ++n) {
        const double d = y_ref[n] - y_sum[n];
        num += d * d;
        den += y_ref[n] * y_ref[n];
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;
    std::printf("TP=3 sum_r(wo_b_block @ wo_a_rank(ob_rank)) vs full wo_b @ wo_a(ob): relL2 = %.3g\n", rel);
    CHECK(std::isfinite(rel) && rel < 1e-6);

    // Toggle default-off / opt-in wiring through the plan env reader (no pack needed).
    {
        ::unsetenv("VJ_DS41_SHARD_ATTN_TP3");
        const vmplan::Ds41Toggles off = vmplan::ds41_toggles_from_env();
        CHECK(!off.shard_attn_tp3);
        ::setenv("VJ_DS41_SHARD_ATTN_TP3", "1", 1);
        const vmplan::Ds41Toggles on = vmplan::ds41_toggles_from_env();
        CHECK(on.shard_attn_tp3);
        ::unsetenv("VJ_DS41_SHARD_ATTN_TP3");
    }

    std::printf(fails ? "test_ds41_shard_attn_tp3 FAIL (%d)\n" : "test_ds41_shard_attn_tp3 PASS\n", fails);
    return fails ? 1 : 0;
}
