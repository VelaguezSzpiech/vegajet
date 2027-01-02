// SPDX-License-Identifier: AGPL-3.0-only
// engram3 for a pass over 2..4 rows, see core/hy41_engram3_rows_abi.hpp. The bodies are those of vj_hy41_engram3.hip and vj_hy41_rows_q8s.hiph (rows64k), included, not copied.
// Groups that wait for another one: the 8 of every row in vj_hy41_site_engram_rows_x, 32 of two waves for four rows; vj_hy41_site4_rows64_relay has 48 of four.
// Compile with -ffp-contract=off. Not for the emulator.
#define VJ_HY_EN3_ROWS
#include "ops/kernels/hy41/vj_hy41_engram3.hip"
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
// This card's partial of one row, 512 of its columns, to both peers: the lines of vj_hy41_site_engram_x at the places of vj_hy41_site4_rows64.
static __device__ __forceinline__ void en3_send(const RowsQ8sSendKA& a, uint32_t g) {
    const uint32_t row = g >> 1, lane = threadIdx.x & 63u, wave = HY_SAME(threadIdx.x >> 6), unit = (g & 1u) * kEn3SendWaves + wave, first = unit * 64u;
    if (row >= a.rows) return;
    const uint32_t quarter = lane & 3u, e = (lane >> 2) * 3u + quarter;
    const bool lines = lane < kSiteLineLanes, more = lines && quarter < 3u && e < kSiteLineRest;
    const uint64_t from = a.partial + uint64_t(row) * (kDim * 4u), at = kSiteRowsLineAt + uint64_t(row) * (kCells * sizeof(Cell)) + uint64_t(unit) * (kSiteWaveLines * kLineBytes) + lane * 16ull;
    float v[4];
    ALL for (uint32_t i = 0; i < 3u; ++i) v[i] = tp<const float>(from + (i * kCells + first) * 4ull)[lane];
    v[3] = tp<const float>(from)[more ? e % 3u * kCells + first + kSiteLineLanes + e / 3u : 0u];
    const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, a.tag);
    if (lines) put_cell(a.tx[0] + at, mine), put_cell(a.tx[1] + at, mine);
}
// rows_q8s of vj_hy41_rows_q8s.hiph for one matrix of 24 records a tile, eight waves of three: the counts are fixed (rows_engram3_spans refuses others), so no group leaves early.
template <uint32_t K> static __device__ __forceinline__ void en3_product(const RowsQ8sKA& a, uint32_t t) {
    constexpr uint32_t W = kEn2Waves, N = kEn2Recs / W;
    static_assert(N * W == kEn2Recs && W >= K);
    __shared__ float part[W * 64u * K];
    const uint32_t lane = threadIdx.x & 63u, wave = HY_SAME(threadIdx.x >> 6), first = wave * N;
    float v[K];
    rows64k<K, kMaxValueCols, false>(a.w[0] + (uint64_t(t) * kEn2Recs + first) * kQ8sRec, a.x + uint64_t(first * 64u) * 4u, N, v);
    ALL for (uint32_t r = 0; r < K; ++r) part[(r * W + wave) * 64u + lane] = v[r];
    __syncthreads();
    if (wave >= K) return;                                             // wave r adds the parts of row r, wave 0 first
    const uint32_t at = wave * W * 64u + lane;
    float s = part[at];
    ALL for (uint32_t j = 1u; j < W; ++j) s += part[at + j * 64u];
    gp<float>(a.y[0])[wave * a.y_step[0] + t * 64u + lane] = s;
}
#define EN3_PRODUCT(K) extern "C" __global__ __launch_bounds__(512, 1) HY_REGS(32) void vj_hy41_rows_q8s8s_k##K(const RowsQ8sSendKA a) { \
    const uint32_t g = HY_SAME(blockIdx.x); if (g < kEn3SendGroups) en3_send(a, g); else en3_product<K>(a.q, g - kEn3SendGroups); }
EN3_PRODUCT(2)
EN3_PRODUCT(3)
EN3_PRODUCT(4)
