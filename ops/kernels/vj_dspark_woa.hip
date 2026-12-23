#ifndef VJ_CPU_EMU
#define VJ_MLA_PART 7
#include "vj_mla_olora_sliding_delta.hip"
#endif
#include "vj_dspark_woa.hpp"

namespace vjdelta {
#ifdef VJ_CPU_EMU
using GlobalFloat = float;
#else
using GlobalFloat = float __attribute__((address_space(1)));
#endif
// Four waves own four output rows. Stage 2048 columns at a time so each
// lane sees the same sequence of 32-weight blocks as single-token decode.
extern "C" __global__ __launch_bounds__(256) void vj_dspark_woa_w4(VjDsparkWoa a) {
    if (!a.queries || a.queries > 5) return;
    __shared__ uint32_t x[5 * 512];
    __shared__ float xs[5 * 64];
    __shared__ int32_t sum8[5 * 64];
    const uint32_t lane = threadIdx.x & 63u, g = blockIdx.y;
#ifdef VJ_CPU_EMU
    const uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 6);
#else
    const uint32_t row = blockIdx.x * 4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
#endif
    const auto* w = reinterpret_cast<const uint8_t*>(a.weights);
    const auto codes = vj_w4_make_src(w);
    const auto scales = vj_w4_make_src(w + (size_t)gridDim.y * a.rows * (a.dg >> 1));
    float acc[5] = {};
    for (uint32_t k = 0; k < a.dg; k += 2048) {
        const uint32_t nb = (a.dg - k < 2048 ? a.dg - k : 2048) >> 5;
        for (uint32_t t = 0; t < a.queries; ++t)
            w4_stage<64>(reinterpret_cast<const GlobalFloat*>(a.x[t]), (size_t)g * a.dg + k, nb,
                         x + t * 512, xs + t * 64, sum8 + t * 64);
        __syncthreads();
        if (row < a.rows && lane < nb) {
            const uint32_t wb = (g * a.rows + row) * (a.dg >> 5) + (k >> 5) + lane;
            const uint4 v = vj_w4_load_b128(codes, wb << 4);
            const float scale = w4_f16_to_f32((uint16_t)vj_w4_load_b16(scales, wb << 1));
#pragma unroll
            for (unsigned t = 0; t < 5; ++t) {
                if (t < a.queries) {
                    const uint32_t b = t * 64 + lane;
                    const uint32_t* q = x + t * 512 + lane;
                    int d = w4_dot_word(v.x, q[0], q[64], 0);
                    d = w4_dot_word(v.y, q[128], q[192], d);
                    d = w4_dot_word(v.z, q[256], q[320], d);
                    d = w4_dot_word(v.w, q[384], q[448], d);
                    acc[t] = fmaf((float)(d - sum8[b]), scale * xs[b], acc[t]);
                }
                w4_sched_fence();
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned t = 0; t < 5; ++t) {
        if (t >= a.queries) continue;
        float z = acc[t];
        z += __shfl_xor(z, 32, 64);
        z += w4_xor_f<16>(z);
        z += w4_xor_f<8>(z);
        z += w4_xor_f<4>(z);
        z += w4_xor_f<2>(z);
        z += w4_xor_f<1>(z);
        if (!lane && row < a.rows) reinterpret_cast<GlobalFloat*>(a.y[t])[g * a.rows + row] = z;
    }
    w4_drain_all();
}
} // namespace vjdelta
