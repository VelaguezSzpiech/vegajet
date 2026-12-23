// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace vjdensev2 {
inline constexpr const char* kObject = "vj_ds41_verify_dense_v2.hsaco";
inline constexpr const char* kM4W4A4Symbol = "vj_verify_dense_v2_m4_w4a4";
inline constexpr const char* kM4Q8Symbol = "vj_verify_dense_v2_m4_q8";
inline constexpr const char* kM4W4A8Symbol = "vj_verify_dense_v2_m4_w4a8";
inline constexpr const char* kM6W4A4Symbol = "vj_verify_dense_v2_m6_w4a4";
inline constexpr const char* kM6Q8Symbol = "vj_verify_dense_v2_m6_q8";
inline constexpr const char* kM6W4A8Symbol = "vj_verify_dense_v2_m6_w4a8";
inline constexpr uint32_t kM4W4A4KernargBytes = 72, kM4Q8KernargBytes = 72, kM4W4A8KernargBytes = 72;
inline constexpr uint32_t kM6W4A4KernargBytes = 72, kM6Q8KernargBytes = 72, kM6W4A8KernargBytes = 72;
inline constexpr uint32_t kW4A4 = 0, kQ8 = 1, kW4A8 = 2, kFuseQ = 1;
inline constexpr uint32_t kThreads = 256, kLanesPerRow = 32, kRowsPerWg = kThreads / kLanesPerRow;
inline constexpr uint32_t kMaxCols = 8192, kChunkBlocks = 2 * kLanesPerRow;

struct Args {
    uint64_t w, ws, x, xs, y;
    uint32_t rows, cols, format, flags;
    uint32_t M, x_tok_bytes, xs_tok_bytes, y_tok_bytes;
};
static_assert(sizeof(Args) == kM4W4A4KernargBytes && sizeof(Args) == kM4Q8KernargBytes &&
              sizeof(Args) == kM4W4A8KernargBytes && sizeof(Args) == kM6W4A4KernargBytes &&
              sizeof(Args) == kM6Q8KernargBytes && sizeof(Args) == kM6W4A8KernargBytes &&
              alignof(Args) == 8 && offsetof(Args, y_tok_bytes) == 68);

constexpr const char* symbol(uint32_t M, uint32_t format) {
    if (M < 2 || M > 6 || format > kW4A8) return nullptr;
    if (M <= 4) return format == kW4A4 ? kM4W4A4Symbol : format == kQ8 ? kM4Q8Symbol : kM4W4A8Symbol;
    return format == kW4A4 ? kM6W4A4Symbol : format == kQ8 ? kM6Q8Symbol : kM6W4A8Symbol;
}
constexpr uint32_t grid(uint32_t rows) {
    return rows ? 1u + (rows - 1u) / kRowsPerWg : 0u;
}
constexpr uint64_t token_extent(uint32_t M, uint32_t stride, uint64_t image) {
    return uint64_t(M - 1u) * stride + image;
}
// MUBUF uses 32-bit offsets and a 0x7fffffff-byte SRD. Validate all extents
// and retain vector alignment, including independent per-token slot strides.
constexpr bool compatible(const Args& a, uint32_t max_m = 6) {
    constexpr uint64_t limit = 0x7fffffffu;
    if (a.M < 1 || a.M > max_m || a.format > kW4A8 || !a.rows || grid(a.rows) > UINT32_MAX / kThreads ||
        !a.cols || a.cols > kMaxCols || (a.cols & 31u) ||
        (a.flags & ~kFuseQ) || !a.w || !a.ws || !a.x || !a.y ||
        (a.w & 15u) || (a.ws & 1u) || (a.y & 3u) || (a.y_tok_bytes & 3u)) return false;
    const uint32_t nb = a.cols >> 5;
    const bool fuse = (a.flags & kFuseQ) != 0;
    const uint32_t align_mask = fuse ? 3u : 15u;
    const uint64_t x_bytes = fuse ? 4u * a.cols : a.format == kW4A4 ? a.cols / 2u : a.cols;
    const uint64_t xs_bytes = uint64_t(nb) * (a.format == kW4A4 ? 8u : 4u);
    const uint64_t y_bytes = uint64_t(a.rows) * 4u;
    return !((a.x | a.x_tok_bytes) & align_mask) && x_bytes <= a.x_tok_bytes && y_bytes <= a.y_tok_bytes &&
           (fuse || (a.xs && !((a.xs | a.xs_tok_bytes) & 3u) && xs_bytes <= a.xs_tok_bytes &&
                     token_extent(a.M, a.xs_tok_bytes, xs_bytes) <= limit)) &&
           token_extent(a.M, a.x_tok_bytes, x_bytes) <= limit && token_extent(a.M, a.y_tok_bytes, y_bytes) <= limit &&
           uint64_t(a.rows) * (a.format == kQ8 ? a.cols : a.cols / 2u) <= limit;
}
}  // namespace vjdensev2
