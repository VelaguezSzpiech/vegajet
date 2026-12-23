// SPDX-License-Identifier: AGPL-3.0-only
// The merged stage launches for 2..4 rows (speculative verify): same stages as the one-token kernels.
#ifndef VJ_GEMV_ROWS
#define VJ_GEMV_ROWS 2
#endif
#ifndef VJ_GEMV_MBURST
#define VJ_GEMV_MBURST 1
#endif
#ifndef VJ_M5N_PF2
#define VJ_M5N_PF2 0
#define VJ_M5N_PF4 0
#endif
#include "ops/kernels/vj_gemv_q8_body.hiph"
#include "ops/kernels/vj_m5n_gdp_stage.hiph"
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#include "ops/kernels/m5n/vj_m5n_mix.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

using namespace vegajet::m5n;

// Kernargs by reference to their segment: by-value structs this large would be copied to scratch.
#define VJ_KERNARG(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()

namespace {
template <bool F32>
__device__ __forceinline__ void set_m() {
    const auto* a = VJ_KERNARG(GemvSetKA);
    const uint32_t bx = blockIdx.x;
    uint32_t p = 0, first = 0;
    while (p < kSetGemvs && bx >= a->end[p]) first = a->end[p++];
    if (p < kSetGemvs) {
        gemv_q8_body<false, false>(*(const GemvQ8FusedKA*)(&a->g[p]), bx - first, 0u, nullptr);
        return;
    }
    const uint32_t f = bx < a->fend0 ? 0u : 1u;
    if (f) first = a->fend0;
    const FmvKA fa{a->f[f].w, a->f[f].x, a->f[f].y, a->f[f].rows};
    if (!F32) {
        fmv_bf16_rows_wg(fa, bx - first, a->m);
        return;
    }
    for (uint32_t t = 0; t < a->m; ++t) {
        uint32_t tid = threadIdx.x;
        VJ_OPAQUE(tid);  // the matrix addresses of a row are computed in that row, not kept in 50 registers through the loop
        if (!F32 || a->bf16[f]) fmv_bf16_wg(fa, bx - first, t, tid);
        else fmv_f32_wg(fa, bx - first, t, tid);
        __syncthreads();  // the partial sums are reused by the next row
    }
}
}  // namespace

#ifndef VJ_M5N_PART2
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_gemv_set_m(const GemvSetKA) { set_m<false>(); }
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_gemv_set_m_f32(const GemvSetKA) { set_m<true>(); }

extern "C" __global__ __launch_bounds__(256, 4) void vj_m5n_stage1_m(const Stage1KA) {
    const auto* k = VJ_KERNARG(Stage1KA);
    uint32_t g = blockIdx.x;
    if (g < k->gdp_wgs) {
        const auto& a = *(const GdpKA*)&k->gdp;
        vjm5ngdp::step4_stage_wg(a, g % a.nh, g / a.nh);
        return;
    }
    g -= k->gdp_wgs;
    if (g < k->ln_wgs) {
        layernorm_wg(*(const m5n::LayerNormArgs*)&k->ln, make_uint3(g, 0u, 0u));
        return;
    }
    g -= k->ln_wgs;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    if (k->moe_waves) {
        if (g == 0u) {  // wave t routes row t, then the group plans the expert items of all rows
            if (wave < k->plan.M) router_topk_wg(*(const m5n::RouterArgs*)&k->router, make_uint3(wave, 0u, 0u));
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            router_plan_wg(*(const m5n::PlanArgs*)&k->plan, make_uint3(0u, 0u, 0u));
            return;
        }
        --g;
    }
    uint32_t w = g * 4u + wave;
    if (w < k->moe_waves) {
        quant_wg(*(const m5n::QuantArgs*)&k->quant, make_uint3(w % 12u, w / 12u, 0u));
        return;
    }
    w -= k->moe_waves;
    if (w >= k->attn_waves) return;
    const uint32_t kv = 4u * k->ln_wgs;  // attention blocks: one layernorm group per row
    if (w < kv) kv_append_wg(*(const m5n::KvAppendArgs*)&k->kv, make_uint3(w & 3u, w >> 2, 0u));
    else attn_q_wg(*(const m5n::AttnQArgs*)&k->q, make_uint3((w - kv) & 1u, (w - kv) >> 1, 0u));
}

#endif
#if defined(VJ_M5N_PART2) || defined(M5N_EMU)  // compiled as vj_m5n_multi2.hip: one file would pass 64 KB of code
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_stage2_m(const Stage2KA) {
    const auto* k = VJ_KERNARG(Stage2KA);
    uint32_t g = blockIdx.x;
    if (g < k->o_wgs) {
        gemv_q8_body<true, false>(*(const GemvQ8FusedKA*)&k->o, g, 0u, VJ_GLOBAL_PTR(const float, k->o_norm));
        return;
    }
    g -= k->o_wgs;
    if (g < k->prep_wgs) {
        idx_prep_wg(*(const m5n::IdxPrepArgs*)&k->prep, make_uint3(g, 0u, 0u));
        return;
    }
    g -= k->prep_wgs;
    moe_up_wg<false, true>(*(const m5n::UpArgs*)&k->up, make_uint3(g % k->items, g / k->items, 0u));
}

extern "C" __global__ __launch_bounds__(1024) void vj_m5n_ar_mix_m(const ArMixKA) {
    const auto* k = VJ_KERNARG(ArMixKA);
    const AllreduceKA& ar = *(const AllreduceKA*)&k->ar;
    const uint32_t tid = threadIdx.x, g = blockIdx.x, m = k->m;
    if (g < m) {
        constexpr uint32_t E = kMixDim / 1024u;
        const uint32_t at = g * kMixDim;
        float u[E];
#pragma unroll
        for (uint32_t e = 0; e < E; ++e) u[e] = ar.x[at + tid + e * 1024u];
        if (!ar_sum<E>(ar, g, at, 1024u, u)) return;
#pragma unroll
        for (uint32_t e = 0; e < E; ++e) ar.x[at + tid + e * 1024u] = u[e];
        write_mix_wg(*(const WriteMixKA*)&k->mix, g, u);
        return;
    }
    if (tid >= m5n::kLatent) return;  // whole waves leave; the barriers below count the other twelve
    __shared__ float sq[12];
    const uint32_t t = g - m, at = m * kMixDim + t * m5n::kLatent;
    const m5n::ReduceArgs& red = *(const m5n::ReduceArgs*)&k->red;
    float v = red.nchunk == 1u ? reduce_row<1>(red, t, tid) : red.nchunk == 2u ? reduce_row<2>(red, t, tid) : reduce_row<4>(red, t, tid);
    if (!ar_sum<1>(ar, g, at, 0u, &v)) return;
    ar.x[at + tid] = v;
    const float s = wave_add(v * v);
    if ((tid & 63u) == 0u) sq[tid >> 6] = s;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 12u; ++w) total += sq[w];
    const uint32_t to = tid - k->lat_first;
    if (to < 256u)
        k->norm.out[t * k->lat_stride + to] = v * (1.0f / sqrtf(total * (1.0f / float(m5n::kLatent)) + k->norm.eps)) * k->norm.gamma[tid];
}
#endif
