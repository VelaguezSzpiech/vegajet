// SPDX-License-Identifier: AGPL-3.0-only
// NemoChonk (Mistral 5 Nano) latent-MoE / sparse-attention kernel ABI, shared by host and device.
// Expert banks use the engine codec VJ_E2M1_G32 (core/m5n_gguf_load.hpp): per expert u32 codes[R*C/8]
// (nibble k of word w = element 8w+k, raw MXFP4 E2M1), then u8 e[R*C/32] (pad 4);
// w = sign*{0,1,2,3,4,6,8,12}[nibble & 7] * 2^(e-128), e == 0 -> 0. Experts are `stride` bytes apart.
#pragma once
#include <stdint.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define M5N_HD __host__ __device__
#else
#define M5N_HD
#endif

namespace m5n {

inline constexpr uint32_t kExperts = 512, kTopK = 10, kLatent = 768, kLatBlk = kLatent / 32;
inline constexpr uint32_t kItemTok = 4;  // tokens sharing one expert weight stream

// Activations fed to the E2M1 kernels are int8 in "split" order: inside every group of 8 elements the even
// elements come first (bytes 0..3), then the odd ones, matching the low/high nibbles of one code word.
M5N_HD inline uint32_t split_src(uint32_t pos) {  // element stored at byte position pos
    const uint32_t o = pos & 7u;
    return (pos & ~7u) + (o < 4u ? 2u * o : 2u * (o - 4u) + 1u);
}

// One unit of expert work: up to kItemTok tokens that selected the same expert.
struct Item { uint32_t expert, ntok, tok[kItemTok], pad[2]; };

struct QuantArgs {  // fp32 [n][dim] -> int8 [n][dim] + fp32 scale [n][dim/32]; grid (ceil(dim/64), n), block 64
    const float* in; int8_t* q; float* s; uint32_t dim, crelu2, split;
};
struct RouterArgs {  // grid M, block 64
    const float* logits;  // [M][512] gate output
    const float* bias;    // [512] router_biases
    int32_t* ids;         // [M][10]
    float* w;             // [M][10] sigmoid / sum * scale
    float scale;          // 3.16
    // Optional (M == 1 decode): also emit the work items, so vj_m5n_router_plan is not launched.
    Item* items; uint32_t* tokref; uint32_t* nitems;  // null when unused
};
struct PlanArgs {  // grid 1, block 256; M <= 512
    const int32_t* ids;
    Item* items;       // [item_capacity(M)]
    uint32_t* tokref;  // [M][10] item*kItemTok + slot (same order as ids)
    uint32_t* nitems;
    uint32_t M;
};
M5N_HD inline uint32_t item_capacity(uint32_t M) {
    const uint32_t a = kTopK * M, b = kExperts + (kTopK * M + kItemTok - 1) / kItemTok;
    return a < b ? a : b;
}
struct UpArgs {  // grid (item_capacity, ceil(hs/64)), block 256. hs = this rank's w1 rows, multiple of 32
    const uint8_t* w1; uint64_t w1_stride;
    const Item* items; const uint32_t* nitems;
    const int8_t* z; const float* zs;  // [M][768] split order, [M][24]
    int8_t* h; float* hsc;             // [item][4][hs] split order, [item][4][hs/32]
    uint32_t hs;
};
struct DownArgs {  // grid (item_capacity, 12, nchunk), block 256
    const uint8_t* w2; uint64_t w2_stride;
    const Item* items; const uint32_t* nitems;
    const int8_t* h; const float* hsc;
    float* part;  // [item][4][nchunk][768]
    uint32_t hs, nchunk;
};
struct ReduceArgs {  // grid (12, M), block 64, nchunk 1|2|4: latent[t] = sum_k w[t][k] * sum_chunk part
    const float* part; const uint32_t* tokref; const float* w; float* latent;  // [M][768]
    uint32_t nchunk;
};
struct NormArgs {  // grid M, block 256: out = gamma * RMSNorm(sum of nparts rank partials)
    const float* latent;  // [nparts][M][768]
    const float* gamma; float* out;
    uint32_t nparts, M; float eps;
};

// ---- Sparse (DSA) attention. KV and indexer keys are replicated on every rank; Q heads are sharded (6/5/5).
inline constexpr uint32_t kHeadDim = 256, kIdxDim = 128, kIdxHeads = 4, kAttnTopk = 2048;
inline constexpr uint32_t kIqueryRow = 132;  // index queries always use Q8 with one FP32 scale
#ifdef M5N_PACKED
#if defined(M5N_V4)
#error The uniform packed cache cannot use the legacy V4 side buffer
#endif
inline constexpr uint32_t kKvRow = 400;    // int8 K[256], int4 V[256], FP32 ks[2], vs[2]
inline constexpr uint32_t kIkeyRow = 68;   // int4 K[128], FP32 scale
#else
inline constexpr uint32_t kKvRow = 528;    // int8 K[256], int8 V[256], FP32 ks[2], vs[2]
inline constexpr uint32_t kIkeyRow = 132;  // int8 K[128], FP32 scale
#endif
inline constexpr uint32_t kKScaleOffset = kKvRow - 16u, kVScaleOffset = kKvRow - 8u;
inline constexpr uint32_t kIkeyScaleOffset = kIkeyRow - 4u;
inline constexpr uint32_t kQRow = 264;      // one attention query head: int8 q[256], f32 qs[2]
inline constexpr uint32_t kChunk = 128;     // selected keys per attention workgroup
inline constexpr uint32_t kMaxLocalHeads = 6;

struct LayerNormArgs {  // grid n, block 256: out = (x - mean) / sqrt(var + eps) * w + b
    const float* in; const float* w; const float* b; float* out; uint32_t dim; float eps;
};
struct KvAppendArgs {  // grid (4, n), block 64: k,v fp32 [n][256] -> KV rows [pos, pos+n)
    const float* k; const float* v; uint8_t* kv; uint32_t pos;
};
struct AttnQArgs {  // grid (2, n*nh), block 64: q fp32 [n][nh][256] -> kQRow rows
    const float* q; uint8_t* out;
};
struct IdxPrepArgs {  // grid M, block 256
    const float* k;   // [M][128] LayerNorm'ed indexer keys
    const float* q;   // [M][4][128] wq_b(LN(x))
    const float* wp;  // [M][4] weights_proj(x)
    uint8_t* ikey;    // indexer key cache, rows [pos, pos+M) written
    uint8_t* iq;      // [M][4] kIqueryRow rows
    float* iw;        // [M][4] = wp / sqrt(512)
    uint32_t pos;
};
struct IdxScoreArgs {  // grid (M, ceil(min(pos+M, nmax)/64)), block 64; token t sees keys 0..pos+t
    const uint8_t* ikey; const uint8_t* iq; const float* iw;
    float* score;  // [M][nmax]
    uint32_t pos, nmax;
};
struct IdxSelectArgs {  // grid M, block 256: positions of the top min(n, topk) scores, ascending, ties by position
    const float* score; uint32_t* sel;  // [M][kAttnTopk]
    uint32_t pos, nmax, topk;
};
struct AttnChunkArgs {  // grid (M, nchunk) with nchunk = ceil(min(pos+M, topk)/128), block 256
    const uint8_t* q;     // [M][nh] kQRow rows
    const uint8_t* kv;    // KV cache
    const uint32_t* sel;  // [M][kAttnTopk], read only when pos+t+1 > topk
    float* part;          // [M][nchunk][nh][256]
    float* stat;          // [M][nchunk][nh][2]  (max score, sum of exp)
    uint32_t pos, nh, nchunk, topk;
};
struct AttnMergeArgs {  // grid (nh, M), block 256
    const float* part; const float* stat; float* out;  // [M][nh][256]
    uint32_t pos, nh, nchunk, topk;
};

}  // namespace m5n
