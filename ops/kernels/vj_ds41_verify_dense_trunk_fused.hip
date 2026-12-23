// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in M=12 dense-trunk fusion object (VJ_DS41_DENSE_TRUNK_FUSED=1).
#define VJ_VERIFY_HELPERS_ONLY
//
// Entry 1: vj_verify_dense_v5_m12_w4a8_trunk(vjshort::Args)
//   Replaces the stock M=12 W4A8 dual dense packet (192 threads, 24 rows/WG, one
//   wave/SIMD at QKV shape) and its following vj_ds41_micro_rms packet.
//   * 512 threads = 8 Wave64s; each WG owns 16 output rows and 4 token panels of
//     3 tokens each (panel = wave>>1, row half = wave&1, lane = tid%8). Every
//     (row, token, lane->K block order) is bit-identical to the stock kernel's
//     8-lane/row reduction: lane blocks ascend l, l+8, ..., per-token fmaf chain
//     and the xor4/2/1 (0x101F/0x081F/0x041F) epilogue are unchanged.
//   * Two 16-block activation tiles are double-buffered in LDS (13,824 B). While
//     consuming slice s, threads prefetch slice s+1 into VGPRs and next weight
//     blocks (one block lookahead), then commit the next tile and take one
//     barrier; 10 barriers/call instead of the stock two-per-slice sequence.
//   * After the last row store, the stock spin-free last-arrival protocol
//     (trunk_sol): __threadfence + atomic_inc32 on f.counter; only the final WG
//     runs the exact vjrmsq::rms_quant_row<true,2,true> map for both RMS rows and
//     all M tokens. No cross-WG spin/wait is introduced.
//
// Entry 2: vj_woa_w4_verify_v3_q_m12(vjdt::WoAQuantArgs)
//   Defined in vj_ds41_verify_woa_quant_m12.hiph (32-row WG WoA + quant tail).

#include "vj_ds41_verify_m12.hpp"
#include "vj_ds41_verify_sol_v2.hpp"
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"
#include "vj_ds41_verify_micro_batch.hpp"
#undef VJ_DS41_RMS_QUANT_ROW_ONLY
#undef VJ_DS41_MICRO_ROWS_ONLY
#include "vj_ds41_verify_short.hpp"
#include "ops/kernels/vj_ds41_verify_dense_trunk_fused.hpp"
#if !VJ_TB_CPU
#include "ops/kernels/vj_ds41_verify_woa_quant_m12.hiph"
#endif

namespace vjdt {
using vjdensev3::kW4A8;
using vjdensev3::Stage;
using vjdensev3::unpack4;

struct alignas(16) DenseTile {
    Stage<6, kW4A8> bank[2];
};
static_assert(sizeof(DenseTile) == 6912, "12 tokens x 16 W4A8 blocks = 6912 B");
struct alignas(16) DenseBufs {
    DenseTile t[2];
};
static_assert(sizeof(DenseBufs) == 13824);

struct DenseW4 {
    uint4 lo;
    uint32_t scale;
};

template <class SRD, class WSRD>
VJ_TB_DEV DenseW4 dense_fetch_w4(SRD w, WSRD ws, uint32_t idx) {
    auto wt = vjds41trunk_b::tb_fetch<kW4A8>(w, ws, idx * 16u, idx * 2u, 0u);
    DenseW4 r{};
    r.lo = wt.lo;
    r.scale = wt.scale;
    return r;
}

// Exact stock vjburst::product<kW4A8> per-token body for this thread's three panel
// tokens at tile column `col` (0..15) of slice base. Integer d chain is identical.
VJ_TB_DEV void dense_consume3(const DenseW4& w, const DenseTile& tile, uint32_t col, uint32_t panel,
                              float (&acc)[3]) {
    using namespace vjdensev3;
    const float scale = vjds41trunk_b::tb_f16(w.scale);
#pragma unroll
    for (uint32_t j = 0; j < 3u; ++j) {
        const uint32_t m = panel * 3u + j;
        const auto& b = tile.bank[m / 6u];
        const uint4 w4 = vjdt_keep_u4(w.lo);
        const uint4 x = b.lo[m % 6u][col];
        int d = vjds41trunk_b::tb_dot4(unpack4<0>(w4.x), x.x, 0);
        d = vjds41trunk_b::tb_dot4(unpack4<4>(w4.x), x.y, d);
        d = vjds41trunk_b::tb_dot4(unpack4<0>(w4.y), x.z, d);
        d = vjds41trunk_b::tb_dot4(unpack4<4>(w4.y), x.w, d);
#if !VJ_TB_CPU
        asm volatile("" : "+v"(d));
#endif
        const uint4 y = b.hi[m % 6u][col];
        d = vjds41trunk_b::tb_dot4(unpack4<0>(w4.z), y.x, d);
        d = vjds41trunk_b::tb_dot4(unpack4<4>(w4.z), y.y, d);
        d = vjds41trunk_b::tb_dot4(unpack4<0>(w4.w), y.z, d);
        d = vjds41trunk_b::tb_dot4(unpack4<4>(w4.w), y.w, d);
        acc[j] = fmaf(float(d), scale * b.sc[m % 6u][col], acc[j]);
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

// Issue this thread's share of one 16-block activation slice (decode error: for
// tid < 384 a 16 B lo/hi half; tid < 192 a 4 B scale). No LDS write until commit.
VJ_TB_DEV void dense_stage_issue(const vjdensev3::DualArgs& a, uint32_t base, uint32_t tid, uint4& v,
                                 uint32_t& sc) {
    v = make_uint4(0u, 0u, 0u, 0u);
    sc = 0u;
    const uint32_t blocks = a.cols >> 5u;
    if (tid < 384u) {
        const uint32_t m = tid >> 5u, k = (tid & 31u) >> 1u, half = tid & 1u;
        if (m < 12u && base + k < blocks) {
            const uint32_t src = m < a.M ? m : 0u;
            const uint32_t off = src * a.x_tok_bytes + (base + k) * 32u + half * 16u;
            v = vjds41trunk_b::tb_ld128_cached(vjds41trunk_b::tb_make_srd(a.x), off);
        }
    }
    if (tid < 192u) {
        const uint32_t m = tid >> 4u, k = tid & 15u;
        if (m < 12u && base + k < blocks) {
            const uint32_t src = m < a.M ? m : 0u;
            sc = vjds41trunk_b::tb_ld32_cached(vjds41trunk_b::tb_make_srd(a.xs),
                                               src * a.xs_tok_bytes + (base + k) * 4u);
        }
    }
}

VJ_TB_DEV void dense_stage_commit(DenseTile& t, uint32_t base, uint32_t tid, const uint4& v, uint32_t sc) {
    (void)base;  // full slices only (host validates cols % 512 == 0)
    if (tid < 384u) {
        const uint32_t m = tid >> 5u, k = (tid & 31u) >> 1u, half = tid & 1u;
        if (m < 12u) {
            const uint4 p = vjds41trunk_b::tb_perm_x16_for_w4(v);
            auto& b = t.bank[m / 6u];
            if (!half) b.lo[m % 6u][k] = p;
            else b.hi[m % 6u][k] = p;
        }
    }
    if (tid < 192u) {
        const uint32_t m = tid >> 4u, k = tid & 15u;
        if (m < 12u) t.bank[m / 6u].sc[m % 6u][k] = vjds41trunk_b::tb_u2f(sc);
    }
}

#if !VJ_TB_CPU
VJ_TB_DEV void dense_trunk_body(const vjshort::Args& f) {
    __shared__ DenseBufs buf;
    __shared__ unsigned last;
    const auto& a = f.dense;
    const uint32_t blocks = a.cols >> 5u;
    if (!dense_shape_ok(a.rows_a, a.rows_b, a.cols, a.M, a.format, a.flags, blocks) ||
        !f.rms.rows[0].base.cols || !f.counter || !a.w_a || !a.ws_a || !a.w_b || !a.ws_b || !a.x || !a.xs ||
        !a.y_a || !a.y_b || (blocks % 32u))
        return;
    const uint32_t split = a.rows_a / kDenseRows;
    if (gridDim.x != dense_grid_x(a.rows_a, a.rows_b) || blockDim.x != kDenseThreads) return;
    const uint32_t tid = threadIdx.x, wave = tid >> 6u, sub = tid & 63u;
    const uint32_t lane = sub & 7u, row_local = sub >> 3u, panel = wave >> 1u, half = wave & 1u;
    const bool second = blockIdx.x >= split;
    const uint32_t locbx = second ? blockIdx.x - split : blockIdx.x;
    const uint32_t row = locbx * kDenseRows + half * 8u + row_local;
    const uint32_t n = second ? a.rows_b : a.rows_a;
    const bool active = row < n;
    const auto w = vjds41trunk_b::tb_make_srd(second ? a.w_b : a.w_a);
    const auto ws = vjds41trunk_b::tb_make_srd(second ? a.ws_b : a.ws_a);
    float acc[3] = {0.f, 0.f, 0.f};
#pragma unroll 1
    for (uint32_t base = 0; base < blocks; base += 32u) {
        if (base) __syncthreads();
        {
            uint4 v0{}; uint32_t sc0 = 0;
            dense_stage_issue(a, base, tid, v0, sc0);
            dense_stage_commit(buf.t[0], base, tid, v0, sc0);
        }
        {
            uint4 v0{}; uint32_t sc0 = 0;
            dense_stage_issue(a, base + 16u, tid, v0, sc0);
            dense_stage_commit(buf.t[1], base + 16u, tid, v0, sc0);
        }
        __syncthreads();
        if (active) {
            const uint32_t rb = row * blocks + base + lane;
            DenseW4 w0 = dense_fetch_w4(w, ws, rb);
            dense_consume3(w0, buf.t[0], lane, panel, acc);
            DenseW4 w1 = dense_fetch_w4(w, ws, rb + 8u);
            dense_consume3(w1, buf.t[0], 8u + lane, panel, acc);
            DenseW4 w2 = dense_fetch_w4(w, ws, rb + 16u);
            dense_consume3(w2, buf.t[1], lane, panel, acc);
            DenseW4 w3 = dense_fetch_w4(w, ws, rb + 24u);
            dense_consume3(w3, buf.t[1], 8u + lane, panel, acc);
        }
    }
    if (active) {
        const uint32_t tbase = panel * 3u;
        const uint64_t yva = second ? a.y_b : a.y_a;
        const uint32_t stride_el = (second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4u;
#pragma unroll
        for (uint32_t j = 0; j < 3u; ++j) {
            float y = acc[j];
            y += vjds41trunk_b::tb_swz32<0x101F>(y);
            y += vjds41trunk_b::tb_swz32<0x081F>(y);
            y += vjds41trunk_b::tb_swz32<0x041F>(y);
            if (!lane) vjds41trunk_b::tb_store_f32(yva, (tbase + j) * stride_el + row, y);
        }
    }
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        auto p = reinterpret_cast<unsigned __attribute__((address_space(1)))*>(f.counter);
        const unsigned limit = gridDim.x - 1u;
        last = __builtin_amdgcn_atomic_inc32(p, limit, __ATOMIC_ACQ_REL, "agent") == limit;
    }
    __syncthreads();
    const bool last_wg = last != 0u;
    if (last_wg) {
        __threadfence();
        asm volatile("buffer_wbinvl1_vol" ::: "memory");
        const uint32_t lwave = threadIdx.x >> 6u;
        for (uint32_t i = lwave; i < 2u * kWoATokens; i += 8u) {
            if (i & 1u) vjrmsq::rms_quant_row<true, 2u, true>(vjmicro::at(f.rms.rows[1], i / 2u));
            else vjrmsq::rms_quant_row<true, 2u, true>(vjmicro::at(f.rms.rows[0], i / 2u));
        }
    }
}
#endif

}  // namespace vjdt

#if !VJ_TB_CPU
extern "C" __global__ __launch_bounds__(vjdt::kDenseThreads, 2) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_dense_v5_m12_w4a8_trunk(vjshort::Args f) {
    vjdt::dense_trunk_body(f);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(vjdt::kWoAThreads, 1) __attribute__((amdgpu_num_vgpr(48)))
void vj_woa_w4_verify_v3_q_m12(vjdt::WoAQuantArgs a) {
    vjdt::woa_quant_m12_body(a);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
