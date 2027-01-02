// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash verify-step (k = 1..4 rows) routed experts Gate+Up: GuS64-rows ABI & host validator.
// Binary-compatible with ffn's DownList (vj_hy41_down_rows_abi.hpp) and directly writes DownRowsKA's
// split2 activation pairs x[64][32][16] + boost[64] (and optionally plain f32 a[k][16][512]).
// Reuses the EXACT pack_gu_row64_expert weight layout of GuS64 v4b (0 extra weight bytes, all 41 MoE layers incl. Mixed L15).
#pragma once
#include <stdint.h>
#include <cstring>
#include "ops/kernels/hy41/vj_hy41_gu_lut_abi.hpp"

namespace vegajet::hy41 {

constexpr uint32_t kGuS64RowsAbi = 0x47555234u;     // "GUR4"
constexpr uint32_t kGuS64RowsMaxK = 4u;
constexpr uint32_t kGuS64RowsMaxD = 64u;
constexpr uint32_t kGuS64RowsChunks = 6u;
constexpr uint32_t kGuS64RowsThreads = 128u;
constexpr uint32_t kGuS64RowsGrid = 960u;           // 16 WGs/CU x 60 CUs (zero CU wave tail)
constexpr uint32_t kGuS64RowsGridL15 = 780u;        // 13 WGs/CU x 60 CUs (4800 B LDS on Mixed L15)
constexpr uint32_t kGuS64RowsPartBytes = 6u * 64u * 1024u * 4u;   // 1,572,864 B (1.5 MiB)
constexpr uint32_t kGuS64RowsSyncChunkOff = 0u;                   // u32[64 * 8] = 2,048 B
constexpr uint32_t kGuS64RowsSyncBoostOff = 2048u;                // u32[64]     =   256 B
constexpr uint32_t kGuS64RowsNibBoostOff  = 2304u;                // u32[64 * 8] = 2,048 B
constexpr uint32_t kGuS64RowsSyncBytes    = 8192u;                // 2 pages, zeroed ONCE at startup
constexpr uint32_t kGuS64RowsXBytes       = 64u * 32u * 16u * 4u; // 131,072 B (matches kDrX)
constexpr uint32_t kGuS64RowsBoostBytes   = 64u * 4u;             // 256 B (matches kDrBoost)

// Binary-identical to ffn's DownList (vj_hy41_down_rows_abi.hpp):
//   counts = D | (n2 << 8) | (n3 << 16) | (n4 << 24)
//   e[0..D-1] sorted by served row count (4, 3, 2, 1):
//     e[i][0] = expert_id (0..511)
//     e[i][1] = byte j holds (row << 4) | slot for j < p; unused bytes repeat byte 0
struct GuRowsList {
    uint32_t counts;
    uint32_t rows;
    uint32_t e[kGuS64RowsMaxD][2];
};
static_assert(sizeof(GuRowsList) == 520);

struct alignas(8) GuS64RowsKA {
    uint64_t w;        // pack_gu_row64_expert weights (exact same as GuS64 v4b)
    uint64_t list;     // GuRowsList / DownList (520 B)
    uint64_t u;        // f32[k][u_step] latent inputs (u_step >= 1536)
    uint64_t wt;       // f32[k * 16] router weights indexed by rs = row*16 + slot (required if x != 0)
    uint64_t part;     // f32[6][64][1024] scratch (1.5 MiB)
    uint64_t sync;     // 8 KiB scratch (zeroed ONCE at startup; winner self-resets to 0)
    uint64_t a;        // optional f32[k][16][512] plain SwiGLU output (written if a != 0)
    uint64_t x;        // optional u32[64][32][16] DownRowsKA split2 output (written if x != 0)
    uint64_t boost;    // optional u32[64] DownRowsKA boost bitmasks (written if x != 0)
    uint32_t stride;   // gu_lut_expert_stride(gf, uf)
    uint32_t u_step;   // floats between consecutive rows of u (>= 1536)
    float clamp;       // 10.0f
    uint32_t rows;     // k in 1..4 (must match list->rows)
    uint32_t grid_wgs; // launched gx
    uint32_t abi;      // kGuS64RowsAbi
};
static_assert(sizeof(GuS64RowsKA) == 96);

inline const char* gu_s64_rows_kernel(uint32_t gf, uint32_t uf) {
    if (gf == 23u && uf == 23u) return "vj_hy41_gu_s64_rows_23";
    if (gf == 21u && uf == 21u) return "vj_hy41_gu_s64_rows_21";
    if (gf == 22u && uf == 22u) return "vj_hy41_gu_s64_rows_22";
    if (gf == 16u && uf == 16u) return "vj_hy41_gu_s64_rows_16";
    if (gf == 18u && uf == 18u) return "vj_hy41_gu_s64_rows_18";
    if (gf == 22u && uf == 18u) return "vj_hy41_gu_s64_rows_22_18";
    return nullptr;
}

inline uint32_t gu_s64_rows_grid(uint32_t gf, uint32_t uf) {
    return (gf != uf) ? kGuS64RowsGridL15 : kGuS64RowsGrid;
}

// The form *_o (vj_hy41_gu_s64_once.hip, switch @once): the same arguments and bits, two differences.
//  - Three and four served rows take one pass: their weights came from card memory and were decoded twice (IQ4_XS, k = 4: 42.6 MB read for 35.1 MB of weights).
//  - One task a group. With 960 groups for 48 D tasks (2016 at D = 42) 96 groups had a third task and the end of the launch was half empty (simulator: 90 %
//    of the groups ended at 47 us, the last at 56). The launch has the groups of 16 k distinct experts, those behind the real number return at once.
constexpr uint32_t gu_s64_once_grid(uint32_t rows) { return rows * 16u * 48u; }
inline const char* gu_s64_once_kernel(const char* old) {
    static const char* const k[][2] = {{"vj_hy41_gu_s64_rows_23", "vj_hy41_gu_s64_rows_23_o"}, {"vj_hy41_gu_s64_rows_21", "vj_hy41_gu_s64_rows_21_o"}, {"vj_hy41_gu_s64_rows_22", "vj_hy41_gu_s64_rows_22_o"},
                                       {"vj_hy41_gu_s64_rows_16", "vj_hy41_gu_s64_rows_16_o"}, {"vj_hy41_gu_s64_rows_18", "vj_hy41_gu_s64_rows_18_o"}, {"vj_hy41_gu_s64_rows_22_18", "vj_hy41_gu_s64_rows_22_18_o"}};
    for (const auto& p : k) { const char *a = p[0], *b = old; while (*a && *a == *b) ++a, ++b; if (*a == *b) return p[1]; }
    return nullptr;
}

#if !defined(__HIP__)
// Exact host twin of ffn's dr_list(): builds sorted distinct-expert list for k = 1..4 rows.
inline bool gu_rows_build_list(GuRowsList& l, const uint32_t (*ids)[16], uint32_t rows, uint32_t experts) {
    uint32_t pos[512][4], n[512]{}, order[64], D = 0;
    if (rows == 0u || rows > kGuS64RowsMaxK || experts == 0u || experts > 512u) return false;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < 16u; ++s) {
            const uint32_t e = ids[r][s];
            if (e >= experts || (n[e] && (pos[e][n[e] - 1u] >> 4) == r)) return false;
            if (!n[e]) order[D++] = e;
            pos[e][n[e]++] = (r << 4) | s;
        }
    }
    l = {};
    uint32_t at = 0, c[5]{};
    for (uint32_t p = 4u; p > 0u; --p) {
        for (uint32_t i = 0; i < D; ++i) {
            if (const uint32_t e = order[i]; n[e] == p) {
                uint32_t b = 0;
                for (uint32_t j = 0; j < 4u; ++j) b |= pos[e][j < p ? j : 0u] << (8u * j);
                l.e[at][0] = e;
                l.e[at][1] = b;
                ++at;
            }
        }
        c[p] = at;
    }
    l.counts = c[1] | (c[2] << 8) | (c[3] << 16) | (c[4] << 24);
    l.rows = rows;
    return true;
}

template <class SpanCheck>
inline bool verify_gu_s64_rows_ka(const GuS64RowsKA& k, uint32_t gx, uint32_t block,
                                  uint32_t gf, uint32_t uf, uint32_t n_experts,
                                  const GuRowsList* opt_list, SpanCheck&& span) {
    if (k.abi != kGuS64RowsAbi || block != kGuS64RowsThreads || gx == 0u || gx != k.grid_wgs) return false;
    if (k.rows == 0u || k.rows > kGuS64RowsMaxK || k.u_step < 1536u || n_experts == 0u || n_experts > 512u) return false;
    const uint32_t expected_stride = gu_lut_expert_stride(gf, uf);
    if (!expected_stride || k.stride != expected_stride) return false;
    if (!k.a && !k.x) return false;
    if (!span(k.w, uint64_t(n_experts) * k.stride, "gu_s64_rows_w")) return false;
    if (!span(k.list, sizeof(GuRowsList), "gu_s64_rows_list")) return false;
    if (!span(k.u, (uint64_t(k.rows - 1u) * k.u_step + 1536u) * 4u, "gu_s64_rows_u")) return false;
    if (!span(k.part, kGuS64RowsPartBytes, "gu_s64_rows_part")) return false;
    if (!span(k.sync, kGuS64RowsSyncBytes, "gu_s64_rows_sync")) return false;
    if (k.a && !span(k.a, uint64_t(k.rows) * 16u * 512u * 4u, "gu_s64_rows_a")) return false;
    if (k.x) {
        if (!k.wt || !k.boost) return false;
        if (!span(k.wt, uint64_t(k.rows) * 16u * 4u, "gu_s64_rows_wt")) return false;
        if (!span(k.x, uint64_t(k.rows) * 16u * 512u * 4u, "gu_s64_rows_x")) return false;
        if (!span(k.boost, uint64_t(k.rows) * 16u * 4u, "gu_s64_rows_boost")) return false;
    }
    if (opt_list) {
        const uint32_t D = opt_list->counts & 255u;
        const uint32_t n2 = (opt_list->counts >> 8) & 255u;
        const uint32_t n3 = (opt_list->counts >> 16) & 255u;
        const uint32_t n4 = opt_list->counts >> 24;
        if (opt_list->rows != k.rows || D == 0u || D > kGuS64RowsMaxD || n4 > n3 || n3 > n2 || n2 > D) return false;
        for (uint32_t i = 0; i < D; ++i) {
            if (opt_list->e[i][0] >= n_experts) return false;
            for (uint32_t j = 0; j < 4u; ++j)
                if (((opt_list->e[i][1] >> (8u * j)) & 255u) >= k.rows * 16u) return false;
        }
    }
    return true;
}
#endif

}  // namespace vegajet::hy41
