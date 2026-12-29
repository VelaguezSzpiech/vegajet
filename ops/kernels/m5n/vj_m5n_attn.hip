// SPDX-License-Identifier: AGPL-3.0-only
// Entry points of the sparse attention kernels; bodies and grids: vj_m5n_attn_body.hiph.
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"

extern "C" __global__ __launch_bounds__(256) void vj_m5n_layernorm(const LayerNormArgs a) { layernorm_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(64) void vj_m5n_kv_append(const KvAppendArgs a) { kv_append_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(64) void vj_m5n_attn_q(const AttnQArgs a) { attn_q_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(256) void vj_m5n_idx_prep(const IdxPrepArgs a) { idx_prep_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(64) void vj_m5n_idx_score(const IdxScoreArgs a) { idx_score_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
extern "C" __global__ __launch_bounds__(256) void vj_m5n_idx_select(const IdxSelectArgs a) { idx_select_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
#ifdef M5N_PACKED
extern "C" __global__ __launch_bounds__(256,6)
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void vj_m5n_attn_chunk(const AttnChunkArgs a) {
#ifdef M5N_PACKED
    extern __shared__ __attribute__((aligned(16))) uint8_t scratch[];
    attn_chunk_wg<false,1u>(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z), reinterpret_cast<float*>(scratch));
#else
    attn_chunk_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z));
#endif
}
extern "C" __global__ __launch_bounds__(256) void vj_m5n_attn_merge(const AttnMergeArgs a) { attn_merge_wg(a, make_uint3(blockIdx.x, blockIdx.y, blockIdx.z)); }
