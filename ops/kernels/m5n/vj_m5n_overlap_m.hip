// SPDX-License-Identifier: AGPL-3.0-only
// Verify steps of 2..4 rows: exchanges that share a launch with work that does not depend on them, and the launches that
// leave the next products' inputs in Q8 form.
#define VJ_GEMV_ROWS 2
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"

#ifndef VJ_M5N_PART2
extern "C" __global__ __launch_bounds__(1024) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_down_mix_fast_m(const DownMixFastKA) {
    const auto* k = VJ_KERNARG(DownMixFastKA);
    if (blockIdx.x < k->m) return mix_row(*(const AllreduceKA*)&k->ar, *(const WriteMixKA*)&k->mix, blockIdx.x);
    const uint32_t g = blockIdx.x - k->m, items = k->items;
    fastm::moe_down_m(*(const m5n::DownArgs*)&k->down, make_uint3(g % items, g / items % 3u, g / items / 3u), 256u);
}
extern "C" __global__ __launch_bounds__(1024) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_ar_mix_fast_m(const MixFastKA) {
    const auto* k = VJ_KERNARG(MixFastKA);
    mix_row(*(const AllreduceKA*)&k->ar, *(const WriteMixKA*)&k->mix, blockIdx.x);
}
extern "C" __global__ __launch_bounds__(1024) void vj_m5n_write_mix_fast_m(const WriteMixKA a) { write_mix_wg<true>(a, blockIdx.x); }

#endif
#if defined(VJ_M5N_PART2) || defined(M5N_EMU)  // compiled as vj_m5n_overlap_m2.hip: one file would pass 64 KB of code
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_up_lat_fast_m2(const UpLatFastKA) { up_lat_fast<2u>(); }
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_up_lat_fast_m4(const UpLatFastKA) { up_lat_fast<4u>(); }
#endif
#ifndef VJ_M5N_PART2
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_stage2_fast_m2(const Stage2FastKA) { stage2_fast<2u>(); }
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_stage2_fast_m4(const Stage2FastKA) { stage2_fast<4u>(); }

extern "C" __global__ __launch_bounds__(256) void vj_m5n_attn_merge_q8(const AttnMergeQ8KA a) {  // grid (nh, M)
    attn_merge_wg(a.a, make_uint3(blockIdx.x, blockIdx.y, 0u));
    const size_t at = (size_t(blockIdx.y) * a.a.nh + blockIdx.x) * m5n::kHeadDim + threadIdx.x;
    fastm::store_q8_lane(a.a.out[at], a.xq + at, (threadIdx.x & 31u) == 0u ? a.xd + (at >> 5) : nullptr);
}
#endif
