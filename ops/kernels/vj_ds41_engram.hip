// SPDX-License-Identifier: AGPL-3.0-only
// DS41 Engram residual injection (inference model Engram.forward), gfx906, decode-friendly.
//
// Inputs per token:
//   hc  [4][dim]   residual streams x[c][d] (fp32, updated in place)
//   ekv [5][dim]   wkv(rows): key[c][d] = ekv[c][d] for c = 0..3, value[d] = ekv[4][d]
//   qk  [4][dim]   pre-multiplied q_weight * k_weight, uploaded once as fp32
// Formula per stream c (all FP32, eps = 1e-20):
//   dot[c]  = sum_d x[c][d] * qk[c][d] * key[c][d]
//             * rsqrt(mean_d x[c][d]^2 + eps) * rsqrt(mean_d key[c][d]^2 + eps) * dim^-0.5
//   gate[c] = sigmoid(copysign(sqrt(max(|dot[c]|, 1e-6)), dot[c]))
//   x[c][d] += gate[c] * value[d]
// One 256-thread workgroup per (token, stream). The workgroup reduces the three sums with a
// 64-lane wave butterfly and a 4-wave LDS combine, then updates its stream in place. AS1 global
// pointers only (no generic flat loads/stores), no scratch, no spills.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_ds41_engram_math.hpp"
#include "vj_bar0_direct_push.hiph"
#include "vj_ds41_engram_gather.hpp"

namespace {
__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64);
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);
    x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);
    x += __shfl_xor(x, 1, 64);
    return x;
}
}  // namespace

// Gather the three disjoint GEMV row ranges before the nonlinear Engram gate.
// Transport FP32 bits unchanged (no FP16 rounding or addition). Each tile has
// equal wire size on all ranks; padding at the end of a shard is never consumed.
extern "C" __global__ __launch_bounds__(256) void vj_ds41_engram_gather(
    const vegajet::engram_gather::Args a) {
#if defined(__HIP_DEVICE_COMPILE__)
    using namespace vegajet;
    using namespace engram_gather;
    const auto& d = a.ar;
    const uint32_t tile = blockIdx.x, tid = threadIdx.x;
    if (!eligible(a.full_rows, d.n) || d.me >= kRanks || d.rows != stride(a.full_rows) ||
        d.tile_rows != kTile || tile >= vmar::ar_tiles(d) || !d.epoch) return;
    const uint32_t i = tile * kTile + tid;
    const uint32_t lo = cut(a.full_rows, d.me), hi = cut(a.full_rows, d.me + 1u);
    using Src = const uint32_t __attribute__((address_space(1)))*;
    using Dst = uint32_t __attribute__((address_space(1)))*;
    const Src src = reinterpret_cast<Src>(d.partial);
    const Dst out = reinterpret_cast<Dst>(d.out);
    if (i < d.rows) {
        const bool real = i < hi - lo;
        const uint32_t v = real ? src[i] : 0u;
        const uint64_t off = rx_offset(a.full_rows, d.epoch, d.me) + 4ull * i;
#pragma unroll
        for (uint32_t c = 0; c < kRanks; ++c)
            if (c != d.me) bar0::store_nt4(d.peer_rx[c] + off, v);
        if (real) out[lo + i] = v;
    }
    if (!bar0::publish_and_wait(d, tile, tid, reinterpret_cast<uint32_t*>(a.status))) return;
#pragma unroll
    for (uint32_t c = 0; c < kRanks; ++c) {
        const uint32_t begin = cut(a.full_rows, c);
        if (c != d.me && i < cut(a.full_rows, c + 1u) - begin) {
            const uint64_t off = rx_offset(a.full_rows, d.epoch, c) + 4ull * i;
            out[begin + i] = bar0::load_nt4(d.rx + off);
        }
    }
#endif
}

// grid = 4 * n_tokens workgroups (one per stream/token), block = 256.
// hc: [n_tokens][4][dim], ekv: [n_tokens][5][dim], qk: [4][dim] (fp32, dim = 5120 for this model family).
extern "C" __global__ __launch_bounds__(256) void vj_ds41_engram(
    float* __restrict__ hc, const float* __restrict__ ekv, const float* __restrict__ qk, uint32_t n_tokens,
    uint32_t dim, float eps) {
    constexpr uint32_t kStreams = 4u;
    constexpr uint32_t kThreads = 256u;
    const uint32_t wg = blockIdx.x;
    const uint32_t stream = wg & (kStreams - 1u);
    const uint32_t token = wg >> 2;
    if (dim == 0u || token >= n_tokens) return;

    const uint64_t hc_base = static_cast<uint64_t>(token) * kStreams * dim;
    const uint64_t kv_base = static_cast<uint64_t>(token) * (kStreams + 1u) * dim;
    const float* __restrict__ x = hc + hc_base + static_cast<uint64_t>(stream) * dim;
    const float* __restrict__ key = ekv + kv_base + static_cast<uint64_t>(stream) * dim;
    const float* __restrict__ value = ekv + kv_base + static_cast<uint64_t>(kStreams) * dim;
    const float* __restrict__ q = qk + static_cast<uint64_t>(stream) * dim;

    const uint32_t tid = threadIdx.x;
    float sx = 0.0f, sk = 0.0f, sd = 0.0f;
    for (uint32_t d = tid; d < dim; d += kThreads) {
        const float xv = x[d];
        const float kv = key[d];
        sx = fmaf(xv, xv, sx);
        sk = fmaf(kv, kv, sk);
        sd = fmaf(xv * q[d], kv, sd);
    }

    sx = wave_sum(sx);
    sk = wave_sum(sk);
    sd = wave_sum(sd);
    __shared__ float sh[3][4];
    if ((tid & 63u) == 0u) {
        const uint32_t w = tid >> 6;
        sh[0][w] = sx;
        sh[1][w] = sk;
        sh[2][w] = sd;
    }
    __syncthreads();

    float tx = 0.0f, tk = 0.0f, td = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) {
        tx += sh[0][w];
        tk += sh[1][w];
        td += sh[2][w];
    }
    const float dot = vj_ds41::engram_dot(td, tx, tk, dim, eps);
    const float gate = vj_ds41::engram_gate(dot);

    float* __restrict__ xo = hc + hc_base + static_cast<uint64_t>(stream) * dim;
    for (uint32_t d = tid; d < dim; d += kThreads) xo[d] = vj_ds41::engram_delta(xo[d], gate, value[d]);
}
