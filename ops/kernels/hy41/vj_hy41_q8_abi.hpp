// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash one-row dense Q8 products: launch arguments, packed layout and all address arithmetic.
// Shared by the kernel, the host and the CPU address proof (tools/hy41_row1_probe.cpp --cpu).
//
// Packed layout ("unit"): nb blocks of 256 weights that are read by one row pass of a workgroup.
//   int8 q[nb*256] | FP16 scale[nb*8]        = nb*272 bytes, the same bytes as the GGUF Q8_0 rows, only reordered.
// A unit holds `sub` consecutive matrix rows of nb/sub blocks each (cols = 256*nb/sub). Matrices that share their input
// are concatenated by rows, matrices whose outputs are added are concatenated by columns (loader, see pack_q8_unit).
#pragma once
#include <stdint.h>
#if defined(__HIP__) || defined(__CUDACC__)
#define VJ_HY_FN __host__ __device__ __forceinline__
#else
#define VJ_HY_FN inline
#endif

namespace vegajet::hy41 {

constexpr uint32_t kQ8Abi = 0x51385931u;  // "Q8Y1"
constexpr uint32_t kQ8MaxSeg = 4u;
constexpr uint32_t kQ8PartFloats = 1024u;  // LDS partial sums of one workgroup: (units per group + 1) * nb

enum Q8Mode : uint32_t {
    kQ8Store = 0u,    // y[r] = W x
    kQ8Add = 1u,      // y[r] += W x
    kQ8SwiGlu = 2u,   // units alternate gate row, up row (sub = 1): y[r] = silu(gate) * up
    kQ8Sigmoid = 3u,  // y[r] = sigmoid(W x)
};

// Matrices that stay as in the file: BF16 (nb*512 bytes per row) and F32 (nb*1024), sub = 1. A lane reads them in 2 or 4 steps of 16 bytes.
enum Q8Fmt : uint32_t { kFmtQ8 = 0u, kFmtBf16 = 1u, kFmtF32 = 2u };

struct alignas(8) Q8Seg {
    uint64_t w;       // packed units
    uint64_t x;       // float[256*nb/sub]
    uint64_t y;       // float[rows]
    uint32_t rows;    // output rows (the last unit may be padded: padded rows are not stored)
    uint32_t wg_end;  // first workgroup after this segment
    uint32_t q, rem;  // group g takes q + (g < rem) steps from step g*q + min(g, rem); a step is 1 unit (2 for SwiGlu)
    uint32_t shape;   // nb | sub << 8 | mode << 16 | fmt << 24
    uint32_t pad;
};
static_assert(sizeof(Q8Seg) == 48);

struct alignas(8) Q8Args {
    Q8Seg s[kQ8MaxSeg];
    uint32_t nseg, abi;
};
static_assert(sizeof(Q8Args) == 200);

VJ_HY_FN uint32_t q8_router_first(uint32_t p, const Q8Args& a) {
    if (a.nseg != 3u) return p;
    const uint32_t start = a.s[1].wg_end, count = a.s[2].wg_end - start;
    return p < count ? start + p : p - count;
}

struct Q8Span {
    uint32_t first, n;
};
VJ_HY_FN Q8Span q8_units(uint32_t g, uint32_t q, uint32_t rem, uint32_t mode) {
    const uint32_t k = mode == kQ8SwiGlu ? 1u : 0u;
    return {(g * q + (g < rem ? g : rem)) << k, (q + (g < rem ? 1u : 0u)) << k};
}
VJ_HY_FN uint32_t dense_unit_bytes(uint32_t nb, uint32_t fmt) { return nb * (fmt == kFmtQ8 ? 272u : fmt == kFmtBf16 ? 512u : 1024u); }
VJ_HY_FN uint32_t dense_steps(uint32_t fmt) { return fmt == kFmtQ8 ? 1u : fmt == kFmtBf16 ? 2u : 4u; }
// First byte of lane l at step p in an F32 or BF16 row: a step of a block is 256 contiguous bytes, 16 per lane.
VJ_HY_FN uint32_t dense_off(uint32_t blk, uint32_t l, uint32_t p, uint32_t fmt) { return ((blk * dense_steps(fmt) + p) << 8) + l * 16u; }
// Activations 4c .. 4c+3 of a lane (c < 4), relative to its block, in the order in which it reads the weights.
VJ_HY_FN uint32_t dense_x_chunk(uint32_t l, uint32_t c, uint32_t fmt) {
    return fmt == kFmtQ8 ? l * 16u + c * 4u : fmt == kFmtBf16 ? (c >> 1) * 128u + l * 8u + (c & 1u) * 4u : c * 64u + l * 4u;
}
// Byte offsets inside a unit for lane l (0..15) of block blk, and the first activation of that lane.
VJ_HY_FN uint32_t q8_off(uint32_t blk, uint32_t l) { return (blk << 8) + (l << 4); }  // 16 bytes
VJ_HY_FN uint32_t q8_scale_off(uint32_t nb, uint32_t blk, uint32_t l) {               // 2 bytes
    return (nb << 8) + (blk << 4) + ((l >> 1) << 1);
}
VJ_HY_FN uint32_t q8_x_index(uint32_t blk, uint32_t cb, uint32_t sub, uint32_t l) {  // 16 floats
    uint32_t b = blk;
    if (sub > 1u && b >= cb) b -= cb;
    if (sub > 2u && b >= cb) b -= cb;
    return (b << 8) + (l << 4);
}

#if !defined(__HIP__)
// raw: nb*8 consecutive GGUF Q8_0 blocks (2-byte scale, 32 int8)
inline void pack_q8_unit(uint8_t* dst, const uint8_t* raw, uint32_t nb) {
    for (uint32_t i = 0; i < nb * 8u; ++i) {
        dst[nb * 256u + 2u * i] = raw[34u * i];
        dst[nb * 256u + 2u * i + 1u] = raw[34u * i + 1u];
        for (uint32_t k = 0; k < 32u; ++k) dst[32u * i + k] = raw[34u * i + 2u + k];
    }
}
#endif
}  // namespace vegajet::hy41
