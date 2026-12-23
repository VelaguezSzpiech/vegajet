// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_FLAT_FUSE=1: M<=6 macro chain (projection + RoPE ring + side tasks).
// Identical Chain ABI (272 B) and arithmetic to vj_verify_macro_chain, but the query WGs
// select consume_block<4> or <6> from a.M and use a 3-deep weight rotation. The M12
// query path is not built into this object (host selects it only for M<=6 fast_ok shapes).
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#include "vj_ds41_verify_macro.hpp"
#include "vj_ds41_verify_macro_chain6_flat.hpp"
#define VJ_ROPE_SNAPSHOT_ONLY
#include "vj_ds41_verify_rope_ring_m.hiph"

namespace vjmacro {
using namespace vjdensev3;
struct alignas(16) FlatChainShared {
    struct {
        vjmacro6f::Image image;
        float out[6][32];
    } q6;
};
static_assert(sizeof(FlatChainShared) == 5568, "flat chain shared union");

template <unsigned MT> VJ_TB_DEV void emit_rows(const Chain& a, const float (&acc)[MT], float (&out)[6][32]) {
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

template <unsigned MT> VJ_TB_DEV void query6(const Chain& a, FlatChainShared& sh) {
    auto& image = sh.q6.image;
    const unsigned tid = threadIdx.x, row = blockIdx.x * 32 + tid / 8, lane = tid % 8, nb = a.cols / 32;
    vjmacro6f::stage<MT>(image, tb_make_srd(a.x), tb_make_srd(a.xs), a.x_stride, a.scale_stride, a.M, nb,
                         tb_uni32(tid / 64), tid % 64);
    __syncthreads();
    float acc[MT]{};
    vjmacro6f::compute_rows<MT>(tb_make_srd(a.w), tb_make_srd(a.ws), image, row, nb, lane, acc);
    emit_rows<MT>(a, acc, sh.q6.out);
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
#ifdef VJ_VERIFY_ULTRA
#define vj_verify_macro_chain_flat vj_verify_macro_chain_ultra
#endif
extern "C" __global__ __launch_bounds__(256, 6)
    __attribute__((amdgpu_num_vgpr(40))) void vj_verify_macro_chain_flat(Chain a) {
    __shared__ FlatChainShared sh;
    unsigned n = a.rope.rows[0] * 16;
    if (blockIdx.x < n) {
#ifdef VJ_VERIFY_ULTRA
        if (a.M == 2u) query6<2>(a, sh);
        else if (a.M == 3u) query6<3>(a, sh);
#else
        if (a.M <= 4u)
            query6<4>(a, sh);
        else
            query6<6>(a, sh);
#endif
    } else
        side(a, blockIdx.x - n);
    __builtin_amdgcn_s_waitcnt(0);
}
} // namespace vjmacro
