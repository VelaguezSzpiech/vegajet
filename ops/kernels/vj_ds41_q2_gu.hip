// SPDX-License-Identifier: AGPL-3.0-only
// Production VJ_Q2G64 routed Gate+Up, Raw M=1 (stage 7 replacement; see vj_ds41_q2_ffn.hpp).
// Grid (24, 6) x 256: blockIdx.y = router slot, blockIdx.x = proj * 12 + 64-row block.
// Wave w streams 20 groups (gu_group(w, i): 20 KiB of codes + 2.5 scale packs) of its block,
// lane == row, with global_load_dwordx4 code tiles D = 4 deep; activations are wave-uniform
// scalar loads of the stock Q8 frame. The four K partials meet in LDS in fixed order and wave 0
// writes the rotated gate / up plane exactly where vj_ds41_fitq_t3_gu_hdr writes it.
#include <hip/hip_runtime.h>
#include "vj_ds41_q2_ffn.hpp"

namespace {
using namespace vjq2ffn;
__device__ __forceinline__ bool admit(const GuArgs& a) {
    return dev::launch_is(gu_threads, gu_grid_x, slots) && a.abi == abi_v1 &&
           a.experts >= slots && a.experts <= 384 && a.gate && a.up && a.frame && a.ids && a.gate_out && a.up_out &&
           !((a.gate | a.up) & 15) && (a.frame & 15) == 8 && !((a.ids | a.gate_out | a.up_out) & 3);
}
} // namespace

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_q2_gu_raw(vjq2ffn::GuArgs a) {
    using namespace vjq2ffn;
    __shared__ float part[gu_waves][lanes];
    if (!admit(a)) return; // nothing but scalar kernarg / packet reads issued
    const U lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const U slot = blockIdx.y, proj = blockIdx.x >= gu_blocks, rb = blockIdx.x - proj * gu_blocks;
    const int id = dev::cptr<int>(a.ids)[slot];
    const uint64_t blk = record(proj ? a.up : a.gate, id, a.experts, gu_expert_bytes) + uint64_t(rb) * gu_block_bytes;
    part[w][lane] = dev::gu_part(blk, w, a.frame + frame_header, lane);
    __syncthreads();
    if (!w) {
        float s = part[0][lane];
#pragma unroll
        for (U i = 1; i < gu_waves; ++i) s = s + part[i][lane];
        const float act_scale = *dev::cptr<float>(a.frame);
        dev::gptr<float>(proj ? a.up_out : a.gate_out)[slot * inter + rb * lanes + lane] = s * act_scale;
        __builtin_amdgcn_s_waitcnt(0); // drain the stores (other waves end with no VMEM outstanding)
    }
}
