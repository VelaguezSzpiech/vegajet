// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_verify_sol_v2.hpp"
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"

namespace vjmacro {
using namespace vjdensev3;
// One wave stages one token's 256 columns. Every octet keeps the same
// block sequence, scale expression, permutation and reduction as V5.
template <unsigned F> VJ_TB_DEV void project(DualArgs a) {
    constexpr unsigned width = 12;
    __shared__ StageStorage<width, 8> tile;
    static_assert(sizeof(tile) <= 7 * 1024);
    const unsigned split = (a.rows_a + vjsol::rows - 1) / vjsol::rows;
    const bool second = blockIdx.x >= split;
    const unsigned t = threadIdx.x, lane = t % 8;
    const unsigned row = (second ? blockIdx.x - split : blockIdx.x) * vjsol::rows + t / 8;
    const unsigned n = second ? a.rows_b : a.rows_a, blocks = a.cols / 32;
    const auto w = tb_make_srd(second ? a.w_b : a.w_a), ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    const auto x = tb_make_srd(a.x);
    float acc[width]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += 8) {
        if (base) __syncthreads();
#pragma nounroll
        for (unsigned m = t / 64; m < width; m += vjsol::threads / 64) {
            const unsigned b = (t / 8) % 8;
            const auto v = m < a.M ? tb_ld128_cached(x, m * a.x_tok_bytes + base * 128 + (t % 64) * 16) : uint4{};
            quantize_stage<width, F>(tile, v, m, b, lane);
        }
        __syncthreads();
        if (row < n) {
            const unsigned b = row * blocks + base + lane;
            auto wt = tb_fetch<F>(w, ws, b * (F == vjdensev3::kQ8 ? 32 : 16), b * 2, 0);
            consume<width, F>(wt, tile, lane, acc);
        }
    }
    if (row >= n) return;
#pragma unroll
    for (unsigned m = 0; m < width; ++m) {
        float y = acc[m];
        y += tb_swz32<0x101F>(y);
        y += tb_swz32<0x081F>(y);
        y += tb_swz32<0x041F>(y);
        if (!lane && m < a.M)
            tb_store_f32(second ? a.y_b : a.y_a, row + m * ((second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y);
    }
}
#define ENTRY(NAME, FORMAT)                                                                                            \
    extern "C" __global__ __launch_bounds__(192, 5)                                                                    \
        __attribute__((amdgpu_num_vgpr(48))) void vj_verify_macro_##NAME(DualArgs a) {                                 \
        project<vjdensev3::FORMAT>(a);                                                                                 \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
ENTRY(w4a4, kW4A4)
ENTRY(q8, kQ8)
ENTRY(w4a8, kW4A8)
#undef ENTRY
} // namespace vjmacro
