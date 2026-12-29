// SPDX-License-Identifier: AGPL-3.0-only
// For coarse_scan only. Both inputs contain exactly the full physical row,
// with invalid tail blocks already masked to negative infinity.
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#ifndef IDX_SHARDS
#define IDX_SHARDS 16
#endif
namespace {
constexpr unsigned sh_count = IDX_SHARDS;
static_assert(sh_count == 8 || sh_count == 16 || sh_count == 32);
struct State {
    unsigned hist[257 * sh_count];
    unsigned sums[16], digit, remaining;
};
__device__ __forceinline__ unsigned before64(uint64_t mask) {
    return __builtin_amdgcn_mbcnt_hi(unsigned(mask >> 32), __builtin_amdgcn_mbcnt_lo(unsigned(mask), 0));
}
template <unsigned WIDTH> __device__ __forceinline__ unsigned inclusive(unsigned v, unsigned l) {
#pragma unroll
    for (unsigned o = 1; o < WIDTH; o *= 2) {
        unsigned u = __shfl_up(v, o, 64);
        if (l >= o) v += u;
    }
    return v;
}
template <unsigned N> __device__ __forceinline__ void choose(const float* row, unsigned* out, State& s) {
    const unsigned tid = threadIdx.x, l = tid & 63u, w = tid >> 6;
    constexpr unsigned per = N / 1024;
    const unsigned first = (w * per) * 64 + l;
    const unsigned shard = (tid & (sh_count - 1)) * 257;
    unsigned prefix = 0, mask = 0, want = 2048;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (unsigned j = 0; j < sh_count / 4; ++j) {
            const unsigned v = tid + 1024 * j;
            s.hist[v + (v >> 8)] = 0;
        }
        __syncthreads();
#pragma unroll 8
        for (unsigned j = 0; j < per; ++j) {
            const unsigned k = f32_key(row[first + 64 * j]);
            if ((k & mask) == prefix) atomicAdd(&s.hist[shard + ((k >> shift) & 255)], 1u);
        }
        __syncthreads();
        unsigned count = 0, upto = 0;
        if (tid < 256) {
#pragma unroll
            for (unsigned j = 0; j < sh_count; ++j)
                count += s.hist[257 * j + 255 - tid];
            upto = inclusive<64>(count, l);
            if (l == 63) s.sums[w] = upto;
        }
        __syncthreads();
        if (tid < 256) {
            upto += (w ? s.sums[0] : 0) + (w >= 2 ? s.sums[1] : 0) + (w == 3 ? s.sums[2] : 0);
            if (upto >= want && upto - count < want) {
                s.digit = 255 - tid;
                s.remaining = want - (upto - count);
            }
        }
        __syncthreads();
        prefix |= s.digit << shift;
        mask |= 255u << shift;
        want = s.remaining;
    }
    unsigned gt = 0, eq = 0;
#pragma unroll 8
    for (unsigned j = 0; j < per; ++j) {
        const unsigned k = f32_key(row[first + 64 * j]);
        gt |= unsigned(k > prefix) << j;
        eq |= unsigned(k == prefix) << j;
    }
    // Packed 16-bit counts stay below 65536, even for an all-equal row.
    unsigned pair = __popc(gt) + (__popc(eq) << 16);
#pragma unroll
    for (unsigned d = 1; d < 64; d *= 2)
        pair += __shfl_xor(pair, d, 64);
    if (!l) s.sums[w] = pair;
    __syncthreads();
    unsigned z = l < 16 ? s.sums[l] : 0;
    unsigned sum = inclusive<16>(z, l) - z;
    const unsigned prior = __shfl(sum, w, 64);
    unsigned used = min(want, prior >> 16);
    unsigned offset = (prior & 65535u) + used;
    unsigned left = want - used;
#pragma unroll 4
    for (unsigned j = 0; j < per; ++j) {
        const unsigned bit = 1u << j;
        const auto ties = __builtin_amdgcn_ballot_w64((eq & bit) != 0);
        const bool take = (gt & bit) || ((eq & bit) && before64(ties) < left);
        const auto keep = __builtin_amdgcn_ballot_w64(take);
        if (take) out[offset + before64(keep)] = first + j * 64;
        offset += __popcll(keep);
        left -= min(left, unsigned(__popcll(ties)));
    }
}
} // namespace
extern "C" __global__ __launch_bounds__(1024)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_stacked_select(const IdxSelectArgs a) {
    __shared__ State state;
    const unsigned t = blockIdx.x;
    const auto* row = a.score + size_t(t) * a.nmax;
    auto* out = a.sel + t * 2048;
    if (a.nmax == 32768)
        choose<32768>(row, out, state);
    else
        choose<16384>(row, out, state);
}
