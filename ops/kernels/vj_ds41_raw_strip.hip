// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_raw_wob.hiph"

namespace vjraw {
struct alignas(8) WoA {
    uint64_t x, w, y;
    uint32_t m, rows, dg, stride, out_stride, flags;
};
static_assert(sizeof(WoA) == 48);

// Four lanes own a block. Each loads its eight BF16s as a single vector
// and writes exactly two dwords: the even/odd Q8 stripes for one W4 word.
__device__ __forceinline__ void stage8(uint64_t x, uint32_t* q, float* scale, int* sum, unsigned tid) {
    const auto src = tb_make_srd(x);
    const auto v0 = tb_ld128_cached(src, tid * 16);
    const auto v1 = tb_ld128_cached(src, tid * 16 + 4096);
    using Reg = uint32_t __attribute__((ext_vector_type(4)));
    asm volatile("" :: "v"(__builtin_bit_cast(Reg, v0)), "v"(__builtin_bit_cast(Reg, v1)));
    #pragma unroll
    for (unsigned i0 = 0; i0 < 2; ++i0) {
        const unsigned j = tid + 256 * i0;
        const uint4 v = i0 ? v1 : v0;
        const unsigned p[4] = {v.x, v.y, v.z, v.w};
        float m = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            m = fmaxf(m, fmaxf(fabsf(tb_u2f(p[i] << 16)), fabsf(tb_u2f(p[i] & 0xffff0000u))));
        m = fmaxf(m, tb_swz32<0x041F>(m));
        m = fmaxf(m, tb_swz32<0x081F>(m));
        const float inv = m > 0.f ? 127.f / m : 0.f;
        unsigned lo, hi;
        int s;
        pack8(v, inv, lo, hi, s);
        s += __builtin_amdgcn_ds_swizzle(s, 0x041F);
        s += __builtin_amdgcn_ds_swizzle(s, 0x081F);
        const unsigned block = j >> 2, pos = (j & 3) * 256 + block;
        q[pos] = lo;
        q[pos + 128] = hi;
        if (!(j & 3)) {
            scale[block] = m * (1.f / 127.f);
            sum[block] = s * 8;
        }
    }
    __syncthreads();
}

template<bool Pair>
__device__ __forceinline__ void woa_tile(WoA a, unsigned row0, unsigned groups) {
    __shared__ uint32_t q[1024];
    __shared__ float scale[128];
    __shared__ int sum[128];
    unsigned tid = threadIdx.x;
    if (!Pair) asm volatile("" : "+v"(tid)); // Rematerialize LDS indices inside the ticket loop.
    const unsigned lane = tid & 63;
    const unsigned row = row0 + (tid >> 6) * (Pair ? 2 : 1);
    stage8(a.x, q, scale, sum, tid);
    const auto w = tb_make_srd(a.w), s = tb_make_srd(a.w + 2048ull * groups * a.rows);
    const unsigned b = row * 128 + lane;
    const uint4 a0 = tb_ld128_stream(w, b * 16), a1 = tb_ld128_stream(w, (b+64) * 16);
    const uint4 b0 = Pair ? tb_ld128_stream(w, (b+128) * 16) : uint4{};
    const uint4 b1 = Pair ? tb_ld128_stream(w, (b+192) * 16) : uint4{};
    const auto sa0 = tb_ld16_stream(s, b * 2), sa1 = tb_ld16_stream(s, (b+64) * 2);
    const auto sb0 = Pair ? tb_ld16_stream(s, (b+128) * 2) : 0;
    const auto sb1 = Pair ? tb_ld16_stream(s, (b+192) * 2) : 0;
    __builtin_amdgcn_sched_barrier(0);
    float r0 = 0.f, r1 = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (!Pair && i) __builtin_amdgcn_sched_barrier(0);
        const unsigned k = lane + 64*i;
        const auto l = make_uint4(q[k], q[k+128], q[k+256], q[k+384]);
        const auto h = make_uint4(q[k+512], q[k+640], q[k+768], q[k+896]);
        const int d0 = tb_w4_xor_dot_corr(i ? a1 : a0, l, h, sum[k]);
        const int d1 = tb_w4_xor_dot_corr(i ? b1 : b0, l, h, sum[k]);
        r0 = fmaf(float(d0), tb_f16(i ? sa1 : sa0) * scale[k], r0);
        r1 = fmaf(float(d1), tb_f16(i ? sb1 : sb0) * scale[k], r1);
    }
    r0 = tb_half_sum(r0 + __shfl_xor(r0, 32, 64));
    if (Pair) r1 = tb_half_sum(r1 + __shfl_xor(r1, 32, 64));
    if (!lane) { tb_store_f32(a.y, row, r0); if (Pair) tb_store_f32(a.y, row+1, r1); }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

#ifndef VJ_WOA_TILE_ONLY
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_raw_woa(WoA a) {
    a.x += 8192ull * blockIdx.y;
    woa_tile<true>(a, blockIdx.y * a.rows + blockIdx.x * 8, gridDim.y);
}

extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_raw_wob(TrunkGemvBArgs a) {
    __shared__ uint4 q[128];
    __shared__ float scale[128];
    stage4<true>(a.x, a.cols >> 5, q, scale);
    const unsigned row = blockIdx.x * 16 + (threadIdx.x >> 5) * 2;
    float y0, y1;
    wob_pair(a, row, threadIdx.x & 31, q, scale, y0, y1);
    y0 = tb_half_sum(y0);
    y1 = tb_half_sum(y1);
    if (!(threadIdx.x & 31)) { tb_store_f32(a.y, row, y0); tb_store_f32(a.y, row+1, y1); }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
#endif
} // namespace vjraw
