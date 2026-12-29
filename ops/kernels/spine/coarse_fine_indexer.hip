// SPDX-License-Identifier: AGPL-3.0-only
// Shared VegaJet gfx906 (MI50 Wave64) Two-Stage Coarse-to-Fine 1M Sparse Indexer kernels.
// Design constraints: Wave64, __launch_bounds__(256), <= 40 VGPR, 0 scratch spill, no flat_load,
// no s_bfe_i64, safe for 250K-1M context lengths.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace vegajet::spine {

// Stage 1: Quest channel-wise [k_min, k_max] block upper-bound scoring.
// Each wave64 scores one coarse block across head_dim D (multiple of 64).
// q:       [D] fp32 query vector
// k_min:   [n_blocks, D] fp16 channel-wise block minimum
// k_max:   [n_blocks, D] fp16 channel-wise block maximum
// out:     [n_blocks] fp32 upper-bound block score
__global__ __launch_bounds__(256, 4)
void vj_spine_quest_coarse_score_f16(
    const float* __restrict__ q,
    const __half* __restrict__ k_min,
    const __half* __restrict__ k_max,
    float* __restrict__ out,
    uint32_t n_blocks,
    uint32_t head_dim,
    float inv_sqrt_d)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_in_blk = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t blk_id = blockIdx.x * 4u + wave_in_blk;
    if (blk_id >= n_blocks) return;

    const uint64_t row_off = static_cast<uint64_t>(blk_id) * static_cast<uint64_t>(head_dim);
    float acc = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 64u) {
        const float qv = q[d];
        const float lo = __half2float(k_min[row_off + d]);
        const float hi = __half2float(k_max[row_off + d]);
        const float p0 = qv * lo;
        const float p1 = qv * hi;
        acc += (p0 > p1) ? p0 : p1;
    }

    // Wave64 butterfly reduction (gfx906 shfl_xor)
    for (int offset = 32; offset > 0; offset >>= 1) {
        acc += __shfl_xor(acc, offset, 64);
    }
    if (lane == 0u) {
        out[blk_id] = acc * inv_sqrt_d;
    }
}

// Stage 2: Exact fine scoring ONLY inside surviving coarse blocks.
// sel_blocks: [n_sel] uint32 coarse block indices selected by Stage 1
// keys:       [total_keys, D] fp16 key cache (or StrideKV s=2 decimated cache)
// out_scores: [n_sel * block_size] fp32 exact dot scores
__global__ __launch_bounds__(256, 4)
void vj_spine_fine_block_score_f16(
    const float* __restrict__ q,
    const __half* __restrict__ keys,
    const uint32_t* __restrict__ sel_blocks,
    float* __restrict__ out_scores,
    uint32_t n_sel,
    uint32_t block_size,
    uint32_t total_keys,
    uint32_t head_dim,
    float inv_sqrt_d)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_in_blk = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t slot = blockIdx.x * 4u + wave_in_blk;
    const uint32_t total_slots = n_sel * block_size;
    if (slot >= total_slots) return;

    const uint32_t s_idx = slot / block_size;
    const uint32_t in_blk = slot % block_size;
    const uint32_t key_idx = sel_blocks[s_idx] * block_size + in_blk;
    if (key_idx >= total_keys) {
        if (lane == 0u) out_scores[slot] = -1e30f;
        return;
    }

    const uint64_t row_off = static_cast<uint64_t>(key_idx) * static_cast<uint64_t>(head_dim);
    float acc = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 64u) {
        acc = fmaf(q[d], __half2float(keys[row_off + d]), acc);
    }
    for (int offset = 32; offset > 0; offset >>= 1) {
        acc += __shfl_xor(acc, offset, 64);
    }
    if (lane == 0u) {
        out_scores[slot] = acc * inv_sqrt_d;
    }
}

}  // namespace vegajet::spine
