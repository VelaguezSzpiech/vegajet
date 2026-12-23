// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-V4.1-Flash-1214 two-level candidate selection (model.py select_candidate_blocks + Indexer level two), gfx906.
//   level 1 (candidate source layer): score each block of `block` positions by its best logit, pin the block holding the
//           query's newest position (score +inf), keep the `topk_blocks` best blocks (fewer reachable blocks than
//           topk_blocks: the -inf leftovers are dropped), expand to a per-position mask.
//   level 2 (every later index layer): logits[i] = mask[i] ? logits[i] : -inf, then the ordinary IndexerTopK(index_topk).
// Selection is an exact 4-pass radix select of the topk_blocks-th key (8 bits / pass, LDS histogram, one workgroup per
// query row); ties on that key keep the lowest block indices (torch.topk leaves tie order unspecified; this is the
// deterministic choice). No scratch, no cross-workgroup traffic.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
constexpr uint32_t kNegInfKey = 0x007fffffu;  // ordered key of -inf
__device__ __forceinline__ uint32_t okey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// score of block b: max over its positions (positions >= width are -inf); the pinned block is +inf
__device__ __forceinline__ uint32_t block_key(const float* __restrict__ lg, uint32_t width, uint32_t len, uint32_t bs,
                                              uint32_t b, uint32_t last) {
    if (b == last) return 0xffffffffu;  // above the key of any finite logit and of +inf (0xff800000)
    float m = __uint_as_float(0xff800000u);          // -inf
    const uint32_t lo = b * bs;
    for (uint32_t i = 0; i < bs; ++i) {
        const uint32_t p = lo + i;
        if (p < width && p < len) m = fmaxf(m, lg[p]);  // positions the query cannot reach are -inf by definition
    }
    return okey(m);
}
}  // namespace

// grid = n_rows, block = 256. lens[row] = number of reachable compressed positions (>= 1); lens == nullptr: len_scalar for
// every row (a decode step: the engine patches the by-value scalar per token).
extern "C" __global__ __launch_bounds__(256) void vj_ds41_cand_select(
    const float* __restrict__ logits, const uint32_t* __restrict__ lens, uint8_t* __restrict__ mask, uint32_t width,
    uint32_t stride, uint32_t block_size, uint32_t topk_blocks, uint32_t len_scalar) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t wcnt[4];
    __shared__ uint32_t sh_thr, sh_rem;
    const uint32_t tid = threadIdx.x, row = blockIdx.x, lane = tid & 63u, wave = tid >> 6;
    const float* lg = logits + (size_t)row * stride;
    uint8_t* mk = mask + (size_t)row * stride;
    const uint32_t nb = (width + block_size - 1u) / block_size;
    const uint32_t len = lens ? lens[row] : len_scalar;  // lens == nullptr: one decode row, the host patches len_scalar
    const uint32_t last = (len == 0u ? 0u : len - 1u) / block_size;
    uint32_t thr = 0, rem = 0;
    const bool all_kept = topk_blocks >= nb;
    if (!all_kept) {
        uint32_t prefix = 0, remaining = topk_blocks;
        for (int pass = 3; pass >= 0; --pass) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = tid; b < nb; b += 256u) {
                const uint32_t k = block_key(lg, width, len, block_size, b, last);
                const bool match = pass == 3 ? true : ((k >> (sh + 8u)) == prefix);
                if (match) atomicAdd(&hist[(k >> sh) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t d = 255u, acc = 0u;
                while (true) {
                    if (acc + hist[d] >= remaining || d == 0u) break;
                    acc += hist[d];
                    --d;
                }
                sh_thr = d;
                sh_rem = remaining - acc;
            }
            __syncthreads();
            prefix = (prefix << 8) | sh_thr;
            remaining = sh_rem;
        }
        thr = prefix;
        rem = remaining;  // how many blocks with key == thr are kept (>= 1)
    }
    // final pass: decide per block, in index order for ties, and write the expanded mask
    uint32_t tie_seen = 0;
    for (uint32_t c0 = 0; c0 < nb; c0 += 256u) {
        const uint32_t b = c0 + tid;
        uint32_t k = 0;
        bool valid = b < nb;
        if (valid) k = block_key(lg, width, len, block_size, b, last);
        const bool reach = valid && k > kNegInfKey;
        const bool tie = !all_kept && valid && k == thr && reach;
        const uint64_t bal = __ballot(tie);
        const uint32_t before = __popcll(bal & ((1ull << lane) - 1ull));
        if (lane == 0u) wcnt[wave] = __popcll(bal);
        __syncthreads();
        uint32_t off = 0, total = 0;
        for (uint32_t w = 0; w < 4u; ++w) {
            if (w < wave) off += wcnt[w];
            total += wcnt[w];
        }
        bool keep = false;
        if (valid) keep = all_kept ? reach : (reach && (k > thr || (tie && tie_seen + off + before < rem)));
        tie_seen += total;
        __syncthreads();
        if (valid) {
            const uint32_t lo = b * block_size;
            for (uint32_t i = 0; i < block_size; ++i)
                if (lo + i < width) mk[lo + i] = (keep && lo + i < len) ? 1u : 0u;
        }
    }
}

// grid = (ceil(width / 256), n_rows), block = 256
extern "C" __global__ __launch_bounds__(256) void vj_ds41_cand_apply(float* __restrict__ logits,
                                                                     const uint8_t* __restrict__ mask, uint32_t width,
                                                                     uint32_t stride) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x, row = blockIdx.y;
    if (i >= width) return;
    const size_t at = (size_t)row * stride + i;
    if (!mask[at]) logits[at] = __uint_as_float(0xff800000u);
}
