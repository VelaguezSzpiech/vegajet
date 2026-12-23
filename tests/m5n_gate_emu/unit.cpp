// SPDX-License-Identifier: AGPL-3.0-only
// The kernel bodies of one source tree behind a C interface; built once per tree (run.sh), GATE_NEW for the changed one.
#define M5N_EMU 1
#define VJ_M5N_GDP_CPU_EMU 1
#define VJ_GDP_DEV inline
#define VJ_GDP_SHARED static
#define VJ_GEMV_ROWS 2
#define VJ_GEMV_MBURST 1
#define VJ_M5N_PF2 0
#define VJ_M5N_PF4 0
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_gemv_q8_body.hiph"
#ifdef GATE_NEW
#include "ops/kernels/vj_m5n_gdp_stage.hiph"
#else
#include "ops/kernels/vj_m5n_gdp_body.hiph"
#endif
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
using namespace vegajet::m5n;
extern "C" {
void k_gdp(const GdpKA* a) {
    emu::launch(a->nh, 4, 1, 256, [&] {
#ifdef GATE_NEW
        vjm5ngdp::step4_stage_wg(*a, blockIdx.x, blockIdx.y);
#else
        vjm5ngdp::step4_wg(*a, blockIdx.x, blockIdx.y);
#endif
    });
}
void k_fmv_rows(const FmvKA* a, uint32_t m) { emu::launch((a->rows + 3) / 4, 1, 1, 256, [&] { fmv_bf16_rows_wg(*a, blockIdx.x, m); }); }
void k_fmv_loop(const FmvKA* a, uint32_t m, int f32) {  // the row loop of vj_m5n_gemv_set_m_f32
    emu::launch((a->rows + 3) / 4, 1, 1, 256, [&] {
        for (uint32_t t = 0; t < m; ++t) {
#ifdef GATE_NEW
            uint32_t tid = threadIdx.x;
            if (f32) fmv_f32_wg(*a, blockIdx.x, t, tid); else fmv_bf16_wg(*a, blockIdx.x, t, tid);
#else
            if (f32) fmv_f32_wg(*a, blockIdx.x, t); else fmv_bf16_wg(*a, blockIdx.x, t);
#endif
            __syncthreads();
        }
    });
}
void k_gemv(const vegajet::ops::GemvQ8FusedKA* a, const float* onorm) {
    emu::launch(a->wg_end[a->nseg - 1], 1, 1, 256, [&] {
        if (onorm) gemv_q8_body<true, false>(*a, blockIdx.x, 0u, onorm);
        else gemv_q8_body<false, false>(*a, blockIdx.x, 0u, nullptr);
    });
}
void k_up(const m5n::UpArgs* a, uint32_t items) {
    emu::launch(items, (a->hs + 63) / 64, 1, 256, [&] {
#ifdef GATE_NEW
        moe_up_wg<false, true>(*a, make_uint3(blockIdx.x, blockIdx.y, 0));
#else
        moe_up_wg(*a, make_uint3(blockIdx.x, blockIdx.y, 0));
#endif
    });
}
void k_down(const m5n::DownArgs* a, uint32_t items, int one, uint32_t block) {
    emu::launch(items, 768 / (block / 4), a->nchunk, block, [&] {
        const uint3 b = make_uint3(blockIdx.x, blockIdx.y, blockIdx.z);
        if (one) moe_down_wg<true>(*a, b, block / 4); else moe_down_wg(*a, b, block / 4);
    });
}
void k_reduce(const m5n::ReduceArgs* a, float* out) {
    emu::launch(12, 1, 1, 64, [&] {
        const uint32_t r = blockIdx.x * 64u + threadIdx.x;
#ifdef GATE_NEW
        out[r] = a->nchunk == 1 ? reduce_row<1, true>(*a, 0u, r) : a->nchunk == 2 ? reduce_row<2, true>(*a, 0u, r) : reduce_row<4, true>(*a, 0u, r);
#else
        out[r] = a->nchunk == 1 ? reduce_row<1>(*a, 0u, r) : a->nchunk == 2 ? reduce_row<2>(*a, 0u, r) : reduce_row<4>(*a, 0u, r);
#endif
    });
}
}
