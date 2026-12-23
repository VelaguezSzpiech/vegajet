// SPDX-License-Identifier: AGPL-3.0-only
// Production VJ_Q2G64 routed Down, Raw M=1 (stage 15 replacement; see vj_ds41_q2_ffn.hpp).
// Grid (40, 6) x 256: blockIdx.y = router slot, blockIdx.x = H128 output group (128 rows).
// Wave w streams K half h = w & 1 (6 groups: 4h..4h+3, 8+2h, 9+2h) of 64-row block 2x + (w >> 1),
// lane == row, one uniform code path for both halves; the
// two K partials of each row meet in LDS, then wave 0 runs the stock raw_down_h128 epilogue:
// the H128 inverse butterfly, 1/sqrt(128) and the output sign plane into the combine input.
#include <hip/hip_runtime.h>
#include "vj_ds41_q2_ffn.hpp"
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#undef VJ_FITQ_HELPERS_ONLY
#undef DEV

namespace {
using namespace vjq2ffn;
__device__ __forceinline__ bool admit(const DownArgs& a) {
    return dev::launch_is(dn_threads, dn_grid_x, slots) && a.abi == abi_v1 &&
           a.experts >= slots && a.experts <= 384 && a.down && a.frames && a.ids && a.signs_out && a.out &&
           !(a.down & 15) && (a.frames & 15) == 8 && !((a.ids | a.signs_out | a.out) & 3);
}
} // namespace

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_q2_down_raw(vjq2ffn::DownArgs a) {
    using namespace vjq2ffn;
    __shared__ float part[dn_waves][lanes];
    if (!admit(a)) return; // nothing but scalar kernarg / packet reads issued
    const U lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const U grp = blockIdx.x, slot = blockIdx.y;
    const uint64_t frame = a.frames + uint64_t(slot) * dn_frame_stride;
    const int id = dev::cptr<int>(a.ids)[slot];
    const uint64_t blk = record(a.down, id, a.experts, dn_expert_bytes) + uint64_t(2 * grp + (w >> 1)) * dn_block_bytes;
    const uint64_t x = frame + frame_header;
    part[w][lane] = dev::down_part(blk, w & 1, x, lane);
    __syncthreads();
    if (!w) {
        using namespace fitq_hdr;
        const float act_scale = *dev::cptr<float>(frame);
        float l = (part[0][lane] + part[1][lane]) * act_scale;
        float r = (part[2][lane] + part[3][lane]) * act_scale;
        stage<1>(l, r, lane); stage<2>(l, r, lane); stage<4>(l, r, lane);
        stage<8>(l, r, lane); stage<16>(l, r, lane); stage<32>(l, r, lane);
        constexpr float norm = 0.08838834764831844f;
        const U j = grp * 128 + lane;
        auto out = dev::gptr<float>(a.out + uint64_t(slot) * dim * 4);
        out[j] = sign((l + r) * norm, a.signs_out, j);
        out[j + 64] = sign((l - r) * norm, a.signs_out, j + 64);
        __builtin_amdgcn_s_waitcnt(0); // drain the stores (other waves end with no VMEM outstanding)
    }
}
