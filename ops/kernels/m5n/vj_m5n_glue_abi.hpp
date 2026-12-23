// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of ops/kernels/m5n/vj_m5n_glue.hip (host + device).
#pragma once
#include <stdint.h>

namespace vegajet::m5n {

// S[s] = S[s] * keep[s] + write[s] * (u + u2), then up to two reads out = gamma * RMSNorm(sum_s g[s] * S[s]).
// u == null: no write (the reads of the first block); u2 may be null. Grid = forward rows, block 1024; dim must be kMixDim.
inline constexpr uint32_t kMixDim = 3072;
// q (optional, one row): out as int8 [dim] and one fp32 scale per 32 values behind it, as the GEMV would quantize it.
struct Read { const float* gamma; float* out; float g[3]; uint8_t* q; };
struct WriteMixKA {
    float* s; const float* u; const float* u2; float keep[3]; float write[3]; float eps; uint32_t dim, nreads;
    Read read[2];
};
// S[0..2] = row `token` of the Q8 embedding. Grid ceil(dim/256), block 256.
struct EmbedKA { const int8_t* q; const uint16_t* d; float* s; uint32_t token, dim; };
// Two launches: _part (grid (argmax_parts(n), rows), block 256) then _final (grid rows, block 64).
// x = [rows][n]; part = [rows][kArgmaxParts] {bits of max, index}; out = [rows]{bits of max, base + index}.
inline constexpr uint32_t kArgmaxPer = 2048, kArgmaxParts = 64;
inline constexpr uint32_t argmax_parts(uint32_t n) { return (n + kArgmaxPer - 1) / kArgmaxPer; }
struct ArgmaxKA { const float* x; uint32_t* part; uint32_t* out; uint32_t n, base; };
// In-place FP32 sum of `count` elements over the ranks through peer-written inboxes; grid ceil(count/256), block 256.
// inbox[p] = [2 banks][3 senders][cap] floats and flags[p] = [3 senders][kArChunks] * 16 u32 of rank p.
inline constexpr uint32_t kArRanks = 3, kArCap = 16384, kArChunks = 64;
struct AllreduceKA {
    float* x;
    float* inbox[kArRanks];
    uint32_t* flags[kArRanks];
    uint32_t* status;  // host word, set on a 2 s timeout
    uint32_t me, count, seq; uint32_t half = 0;
    // Self-validating exchange (tag != kNoTag, merged launches only): a cell is one 8-byte store {3 x fp16, tag}, so the
    // receiver polls the data itself: no store acknowledgement, no flag, no second load. Every launch of a layout class
    // writes all cells of that class, and `tag` counts the launches of the class: a cell never holds the awaited tag early.
    uint64_t* tx[kArRanks] = {};        // this rank's cells in rank p's memory
    const uint64_t* rx[kArRanks] = {};  // rank p's cells here
    uint32_t tag = 0xFFFFFFFFu; };
inline constexpr uint32_t kNoTag = 0xFFFFFFFFu, kCellTiles = 8, kCellClasses = 13;
struct ActKA { const float* x; float* y; uint32_t n; };
// y[t][r] = W[r] . x[t], fp32 W [rows][kMixDim]; grid (ceil(rows/4), forward rows), block 256.
// vj_m5n_fmv_bf16: same, w = bf16 (upper halves of fp32 values whose lower halves are all zero).
struct FmvKA { const float* w; const float* x; float* y; uint32_t rows; };

}  // namespace vegajet::m5n
