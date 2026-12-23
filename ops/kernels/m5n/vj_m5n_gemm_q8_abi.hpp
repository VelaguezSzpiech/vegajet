// SPDX-License-Identifier: AGPL-3.0-only
// Host/device ABI for coalesced BK=128 prefill Q8 GEMM (32x32 and 16x32 tiles, strictly <=32x32)
// and Split-K=4 tiled BF16/F32 router GEMM on gfx906.
#pragma once
#include <cstdint>

namespace vegajet::m5n {

// Q8_0 (int8 codes + f16 scale/32) x Q8_1 (int8 codes + f32 scale/32) prefill GEMM.
// Passed by value directly in VRAM kernarg (no host descriptor indirection).
// Grid: (ceil(M / BT), ceil(N / 32), 1), block: 256 (BT=32) or 128 (BT=16).
// For fused Q8 output epilogues (_crelu2_q8, _splitq8):
//   out_q: int8  [M][y_ld]        (y_ld in elements, multiple of 32; supports column offset via out_q/out_s base)
//   out_s: float [M][y_ld / 32]
// For plain fp32 output:
//   out_q = reinterpret_cast<int8_t*>(y_f32), out_s = nullptr, y_ld in floats.
struct GemmQ8KA {
    const int8_t* wq;     // [N][K] int8
    const uint16_t* wd;   // [N][K/32] f16 scales
    const int8_t* xq;     // [M][x_ld] int8
    const float* xs;      // [M][x_ld/32] f32 scales
    void* out_q;          // fp32 y [M][y_ld] OR int8 out_q [M][y_ld]
    float* out_s;         // unused for fp32, or f32 out_s [M][y_ld/32]
    uint32_t N, K, M;     // K % 32 == 0
    uint32_t x_ld, y_ld;  // row strides in elements (x_ld >= K, x_ld % 32 == 0; y_ld >= N)
    uint32_t sk;          // Split-K factor (0 or 1 = no split; >1 writes [sk][M][N] fp32 partials)
};
static_assert(sizeof(GemmQ8KA) == 72, "GemmQ8KA layout");

// Deterministic Split-K reduction + optional crelu2+Q8 / splitQ8 epilogue.
// Grid: (ceil(N / 128), M, 1), block: 128 (4 x 32-lane half-waves, 0 LDS, 0 barriers).
struct SkReduceKA {
    const float* part;    // [sk][M][N] fp32 partials in L2
    void* out_q;          // fp32 y [M][y_ld] OR int8 out_q [M][y_ld]
    float* out_s;         // unused for fp32, or f32 out_s [M][y_ld/32]
    uint32_t N, M, y_ld, sk;
};

// Split-K=4 tiled BF16/F32 Router GEMM: W [N][3072] x X [M][3072] -> part [4][M][N].
// Grid: (ceil(M / 32), ceil(N / 16), 4), block: 128.
// Deterministic reduction over the 4 splits is fused into vj_m5n_router_topk_sk4.
struct RouterGemmKA {
    const void* w;    // uint16_t (bf16) or float (f32) [N][K]
    const float* x;   // [M][K] fp32
    float* part;      // [4][M][N] fp32
    uint32_t N, K, M; // K == 3072 (multiple of 128)
    uint32_t pad;
};
static_assert(sizeof(RouterGemmKA) == 40, "RouterGemmKA layout");

// Batched embed: S[t][0..2][0..dim-1] = embed(toks[t]) for t < M.
// Grid: (ceil(dim / 256), M), block: 256. Strictly M <= 60 (< 64).
inline constexpr uint32_t kMaxPrefillChunk = 60;
struct EmbedBatchKA {
    const int8_t* q;
    const uint16_t* d;
    float* s;
    uint32_t dim, M;
    uint32_t toks[kMaxPrefillChunk];
};

// Batched Q8 quantization of a single [M][dim] fp32 matrix (or fused in write_mix).
struct WriteMixQ8KA {
    float* s;
    const float* u;
    const float* u2;
    float keep[3];
    float write[3];
    float eps;
    uint32_t dim, nreads;
    struct ReadQ8 {
        const float* gamma;
        float* out_f;    // optional fp32 output (may be null if only Q8 needed)
        int8_t* out_q;   // optional Q8 codes [M][dim] (may be null)
        float* out_s;    // optional Q8 scales [M][dim/32]
        float g[3];
        uint32_t pad;
    } read[2];
};

}  // namespace vegajet::m5n
