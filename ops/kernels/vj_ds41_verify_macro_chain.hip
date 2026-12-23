// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#include "vj_ds41_verify_macro.hpp"
#include "vj_ds41_verify_macro_chain6.hpp"
#define VJ_ROPE_SNAPSHOT_ONLY
#include "vj_ds41_verify_rope_ring_m.hiph"

namespace vjmacro {
using namespace vjdensev3;
// The two projection paths are mutually exclusive per work-group and the side path uses no
// shared memory, so one 5,568 B union keeps the work-group LDS at <= 8 KiB (8 waves/SIMD with
// <=32 VGPR) instead of 10,560 B (6 waves/SIMD).
struct alignas(16) ChainShared {
    union {
        struct {
            vjmacro6::Image image;
            float out[6][32];
        } q6;
        struct {
            vjdensev3::StageStorage<12, 8> tile;
            float out[12][32];
        } q12;
    };
};
static_assert(sizeof(ChainShared) == 5568, "W81 chain shared union");
// Shared projection epilogue: the same xor-4/2/1 swizzle tree per token,
// one barrier, then the RoPE tail and the FP32 store for tokens < M.
template <unsigned MT> VJ_TB_DEV void emit_rows(const Chain& a, const float (&acc)[MT], float (&out)[MT][32]) {
    const unsigned tid = threadIdx.x, lane = tid % 8;
#pragma unroll
    for (unsigned m = 0; m < MT; ++m) {
        float y = acc[m];
        y += tb_swz32<0x101F>(y);
        y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0x4e, 15, 15, false));
        y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0xb1, 15, 15, false));
        if (!lane) out[m][tid / 8] = y;
    }
    __syncthreads();
    const unsigned m = tid / 16, p = tid % 16, col = blockIdx.x * 32 + p * 2;
    if (m >= a.M) return;
    float lo = out[m][2 * p], hi = out[m][2 * p + 1];
    if (col % 512 >= 448) {
        const auto freq = reinterpret_cast<csa_gcf32*>(a.rope.table[0]);
        float s, c;
        vj_csa::sincosf_local(float(a.pos + m) * freq[(col % 512 - 448) / 2], &s, &c);
        vj_csa::rope_pair(lo, hi, c, s, 1, &lo, &hi);
    }
    auto dst = reinterpret_cast<csa_gf32*>(a.rope.x[0] + m * a.stride[0]);
    dst[col] = lo;
    dst[col + 1] = hi;
}

// M=7..12 path (not exercised by the live M<=6 model verify): same math as
// vjdensev3::consume<12, kW4A4>, with per-token memory clobbers so the 12 token reads are not
// all hoisted into live VGPRs at once. Keeps the whole object <= 32 VGPR with zero spills.
VJ_TB_DEV void consume12_q(const TrunkBlock w, const StageStorage<12, 8>& s, unsigned b, float (&acc)[12]) {
    const float scale = tb_f16(w.scale);
    const uint4 wv = w.lo;
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (unsigned m = 0; m < 12u; ++m) {
        const uint4 x = s.lo[m][b];
        int32_t d = tb_dot8(wv.x, x.x, 0);
        d = tb_dot8(wv.y, x.y, d);
        d = tb_dot8(wv.z, x.z, d);
        d = tb_dot8(wv.w, x.w, d);
        acc[m] = fmaf(float(d), scale * s.sc[m][b], acc[m]);
        asm volatile("" ::: "memory");
    }
}

// The two octets for a RoPE pair are in one wave. Never reread a Q row
// from global memory and never wait for another projection WG.
VJ_TB_DEV void query(const Chain& a, ChainShared& sh) {
    constexpr unsigned F = vjdensev3::kW4A4;
    auto& tile = sh.q12.tile;
    const unsigned tid = threadIdx.x, row = blockIdx.x * 32 + tid / 8, lane = tid % 8;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    float acc[12]{};
#pragma nounroll
    for (unsigned base = 0; base < a.cols / 32; base += 8) {
        if (base) __syncthreads();
        if (tid < 96) {
            const unsigned m = tid / 8, src = m < a.M ? m : 0;
            tile.lo[m][lane] = tb_ld128_cached(x, src * a.x_stride + (base + lane) * 16);
            tile.sc[m][lane] = tb_u2f(tb_ld32_cached(xs, src * a.scale_stride + (base + lane) * 8));
        }
        __syncthreads();
        const unsigned b = row * (a.cols / 32) + base + lane;
        auto wt = tb_fetch<F>(w, ws, b * 16, b * 2, 0);
        consume12_q(wt, tile, lane, acc);
    }
    emit_rows<12>(a, acc, sh.q12.out);
}


// W77 M <= 6 fast path, see vj_ds41_verify_macro_chain6.hpp.
VJ_TB_DEV void query6(const Chain& a, ChainShared& sh) {
    auto& image = sh.q6.image;
    const unsigned tid = threadIdx.x, row = blockIdx.x * 32 + tid / 8, lane = tid % 8, nb = a.cols / 32;
    vjmacro6::stage(image, tb_make_srd(a.x), tb_make_srd(a.xs), a.x_stride, a.scale_stride, a.M, nb,
                    tb_uni32(tid / 64), tid % 64);
    __syncthreads();
    float acc[vjmacro6::kM]{};
    vjmacro6::compute_rows(tb_make_srd(a.w), tb_make_srd(a.ws), image, row, nb, lane, acc);
    emit_rows<vjmacro6::kM>(a, acc, sh.q6.out);
}
VJ_TB_DEV void side(const Chain& a, unsigned job) {
    const unsigned m = job % a.M, task = 1 + job / a.M, tid = threadIdx.x, pos = a.pos + m;
    uint64_t x = 0, table = 0;
    unsigned rows = 0, dim = 0, delta = 0;
    int sign = 0;
#pragma unroll
    for (unsigned t = 1; t < vjds41spec::kRopeMultiMax; ++t)
        if (t == task) {
            x = a.rope.x[t] + m * a.stride[t];
            table = a.rope.table[t];
            rows = a.rope.rows[t];
            dim = a.rope.dim[t];
            sign = a.rope.sign[t];
            delta = a.rope.pos[t];
        }
    if (task == a.kv) {
        if (tid >= 128) return;
        if (a.undo) verify_rope_snapshot(a.ring, a.undo, pos, m, tid);
        float v[4];
        float mx = vj_csa::rope_ring_load(x, table, pos, tid, v);
#pragma unroll
        for (unsigned mask = 1; mask < 8; mask *= 2) {
            const float f = __shfl_xor(mx, mask, 64);
            mx = f > mx ? f : mx;
        }
        vj_csa::rope_ring_store(a.ring + (pos % 128) * 528, tid, v, mx);
    } else {
        vjds41spec::RopeRingFusedArgs r{};
        r.ring_task = r.rope.n = 1;
        r.rope.x[0] = x;
        r.rope.table[0] = table;
        r.rope.rows[0] = rows;
        r.rope.dim[0] = dim;
        r.rope.sign[0] = sign;
        r.rope.pos[0] = pos + delta;
        for (unsigned p = tid; p < rows * 32; p += 256)
            vj_csa::attn_chain_side_pair(r, p);
    }
}
extern "C" __global__ __launch_bounds__(256, 8)
    __attribute__((amdgpu_num_vgpr(32))) void vj_verify_macro_chain(Chain a) {
    __shared__ ChainShared sh;
    unsigned n = a.rope.rows[0] * 16;
    if (blockIdx.x < n) {
        if (vjmacro6::fast_ok(a.M, a.cols))
            query6(a, sh);
        else
            query(a, sh);
    }
    else
        side(a, blockIdx.x - n);
    __builtin_amdgcn_s_waitcnt(0);
}
} // namespace vjmacro
