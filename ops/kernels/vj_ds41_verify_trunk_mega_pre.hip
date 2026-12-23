// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_verify_trunk_mega.hpp"
#define VJ_PAIR_HELPERS_ONLY
#include "vj_ds41_verify_dense_pair.hip"
#undef VJ_PAIR_HELPERS_ONLY

namespace vjtm {
// M4 and M6 share the 32-block body. For M4 use dense_pair's 48
// producers per wave, and leave the final two accumulator slots untouched.
template <unsigned M>
VJ_TB_DEV void pre_stage(vjpair::Tile<M>& tile, const Post& a, unsigned t, unsigned base) {
    if constexpr (M == 6) {
        if (a.M <= 4) {
            if (t % 64 >= 48) return;
            t = (t / 64) * 48 + t % 64;
            if (t >= 128) return;
        }
    }
    vjpair::stage<M, vjdensev3::kW4A8>(tile, a, t, base);
}

// Roll the four narrow octets so all three widths fit in one entry.
template <unsigned M>
VJ_TB_DEV void pre_product(const vjpair::Tile<M>& tile, vjdensev3::TrunkBlock cur, vjdensev3::TrunkSrd w,
                          vjdensev3::TrunkSrd ws, unsigned block, unsigned lane, unsigned tokens, float (&acc)[M]) {
    using namespace vjdensev3;
    constexpr unsigned F = vjdensev3::kW4A8, span = vjpair::Tile<M>::span;
#pragma nounroll
    for (unsigned i = 0; i < span; i += 8) {
        TrunkBlock next{};
        if (i + 8 < span) {
            next = vjpair::fetch<F>(w, ws, block + i + 8);
#if !VJ_TB_CPU
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        consume<M, F>(cur, tile, lane + i, acc, M == 6 && tokens <= 4 ? 4 : M);
        cur = next;
    }
}

#if !VJ_TB_CPU
// fold_pre admits only W4A8, K=5120. Every panel is full, even at span 32.
template <unsigned M>
VJ_TB_DEV void pre_panel(const Post& a, vjpair::Tile<M>& tile, bool second, unsigned row) {
    using namespace vjdensev3;
    constexpr unsigned F = vjdensev3::kW4A8, span = vjpair::Tile<M>::span;
    const unsigned lane = threadIdx.x % 8;
    const bool valid = row < (second ? a.rows_b : a.rows_a);
    auto w = tb_make_srd(second ? a.w_b : a.w_a), ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    unsigned offset = (valid ? row : 0) * 160 + lane;
    float acc[M]{};
#pragma nounroll
    for (unsigned base = 0; base < 160; base += span) {
        if (base) __syncthreads();
        auto cur = vjpair::fetch<F>(w, ws, offset + base);
        unsigned t = threadIdx.x;
        asm volatile("" : "+v"(t));
        pre_stage(tile, a, t, base);
        __syncthreads();
        pre_product(tile, cur, w, ws, offset + base, lane, a.M, acc);
    }
    if (!valid) return;
#pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        float y = reduce(acc[m]);
        if (!lane && m < a.M)
            tb_store_f32(second ? a.y_b : a.y_a, row + m * ((second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y);
    }
}
#endif
} // namespace vjtm

#if !VJ_TB_CPU
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"

extern "C" __global__ __launch_bounds__(192)
    __attribute__((amdgpu_num_vgpr(48))) void vj_ds41_verify_trunk_mega_pre(vjtm::Pre f) {
    __shared__ unsigned last;
    __shared__ union {
        vjpair::Tile<6> medium;
        vjpair::Tile<12> wide;
    } tile;
    const auto& a = f.dense;
    // The inherited separate-tail grid can have an extra WG. It must still vote.
    if (blockIdx.x < vjsol::stream_grid(a)) {
        unsigned wave = blockIdx.x * 3 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
        auto r = vjpair::route(wave, a.rows_a, a.rows_b);
        unsigned row = r.start + threadIdx.x / 8 % 8;
        if (a.M == 1) {
            if (row < (r.second ? a.rows_b : a.rows_a)) {
                float y = vjtm::strip<true, 14>(a, r.second, row, 0, 0, 0.f, threadIdx.x % 8);
#pragma nounroll
                for (unsigned base = 112; base < 160; base += 16)
                    y = vjtm::strip<true, 2>(a, r.second, row, 0, base, y, threadIdx.x % 8);
                y = vjtm::reduce(y);
                if (!(threadIdx.x % 8)) vjdensev3::tb_store_f32(r.second ? a.y_b : a.y_a, row, y);
            }
        } else if (a.M <= 6) vjtm::pre_panel(a, tile.medium, r.second, row);
        else vjtm::pre_panel(a, tile.wide, r.second, row);
    }
    // Release every producer before the ticket. Non-last groups retire;
    // the final atomic wraps to zero before the next barrier packet.
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        auto p = reinterpret_cast<unsigned __attribute__((address_space(1)))*>(f.counter);
        unsigned limit = gridDim.x - 1;
        last = __builtin_amdgcn_atomic_inc32(p, limit, __ATOMIC_ACQ_REL, "agent") == limit;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        asm volatile("buffer_wbinvl1_vol" ::: "memory");
        vjtm::continuation(f, __builtin_amdgcn_readfirstlane(threadIdx.x / 64), [](const auto& row) {
            vjrmsq::rms_quant_row<true, 2, true, true>(row);
        });
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
