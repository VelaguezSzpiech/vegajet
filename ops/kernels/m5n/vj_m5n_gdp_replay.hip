// SPDX-License-Identifier: AGPL-3.0-only
// L=16 GDP replay. The existing per-lane eight-state ring becomes:
// relative slots 0,1: alternating checkpoints (acceptance can cross a flush)
// slots 2..5: 32 updates, 8 per slot, 580 floats each. Only 20 are live.
// slot 6: optional export. The conv ring retains its usual 5-token bound.
// Unaccepted suffixes are overwritten on the next step from the accepted pos.
#include "ops/kernels/m5n/vj_m5n_gdp_replay_abi.hpp"
#include "ops/kernels/vj_m5n_gdp_body.hiph"

namespace vjm5ngdp {
using vegajet::m5n::GdpReplayKA;
using vegajet::m5n::GdpReplayRun;
VJ_GDP_DEV float replay_xor(float value, uint32_t tid, uint32_t mask) {
#ifdef VJ_M5N_GDP_CPU_EMU
    return __shfl_xor(value, mask, 64);
#else
    uint32_t lane = tid;
    VJ_OPAQUE(lane);
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(((lane & 63) ^ mask) << 2, __builtin_bit_cast(int, value)));
#endif
}
VJ_GDP_DEV float replay_sum(float value, uint32_t tid) {
#pragma unroll
    for (unsigned i = 1; i < 16; i <<= 1) value += replay_xor(value, tid, i);
    return value;
}
VJ_GDP_DEV void replay_norm(uint32_t tid, float* y, float* scratch) {
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
        float v = y[p * 256 + tid];
        v *= v;
#pragma unroll
        for (unsigned i = 32; i; i >>= 1) v += replay_xor(v, tid, i);
        if (!(tid & 63)) scratch[p * 4 + (tid >> 6)] = v;
    }
    __syncthreads();
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
        const unsigned i = p * 256 + tid, b = i >> 7;
        float inv = rsqrtf(scratch[b * 2] + scratch[b * 2 + 1] + 1e-6f);
        if (!b) inv *= 0.08838834764831845f;
        y[i] *= inv;
    }
}
VJ_GDP_DEV uint64_t replay_slot(const GdpKA& a, uint32_t h, uint32_t slot) {
    return a.s_ring + uint64_t((slot & 7u) * a.nh + h) * kState * 4u;
}
VJ_GDP_DEV uint64_t replay_entry(const GdpKA& a, uint32_t h, uint32_t origin, uint32_t offset) {
    return replay_slot(a, h, origin + 2u + ((offset >> 3) & 3u)) + (offset & 7u) * 580u * 4u;
}
VJ_GDP_DEV void replay_step(const GdpKA& a, uint32_t origin, uint32_t h, uint32_t group) {
    VJ_GDP_SHARED float y[kConv];
    VJ_GDP_SHARED float scratch[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t row = group * 16 + (tid >> 4), c0 = (tid & 15u) * 8;
    const uint32_t d = a.pos - origin;
    const uint64_t base = replay_slot(a, h, origin + ((d >> 4) & 1u));
    float s[8] = {};
    if (origin || d >= 16) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            s[i] = VJ_GLOBAL_PTR(const float, base)[row * 128 + c0 + i];
    }
    // Read each update once per quarter-head into LDS, avoiding a separate
    // global vector gather per state row. Replaying only needs the residuals.
    for (uint32_t t = d & ~15u; t < d; ++t) {
        const uint64_t e = replay_entry(a, h, origin, t);
        y[tid] = VJ_GLOBAL_PTR(const float, e)[tid];
        if (tid < 128) y[256 + tid] = VJ_GLOBAL_PTR(const float, e)[256 + tid];
        if (tid < 48) {
            const uint32_t i = 384 + (tid >> 4) * 64 + group * 16 + (tid & 15);
            y[i] = VJ_GLOBAL_PTR(const float, e)[i];
        }
        if (!tid) y[576] = *VJ_GLOBAL_PTR(const float, e + 576 * 4);
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < 3; ++j) {
            const float dv = y[384 + j * 64 + row];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                s[i] = fmaf(dv, y[j * 128 + c0 + i], j ? s[i] : y[576] * s[i]);
                VJ_GDP_SCHED_FENCE(s[i]);
            }
        }
        __syncthreads();
    }
    const uint32_t ch = a.nh * kConv;
    for (uint32_t t = 0; t < a.m; ++t) {
        uint32_t tv = tid;
        VJ_GDP_SCHED_FENCE(tv);
        const uint32_t pos = a.pos + t;
        const uint64_t u = a.proj + uint64_t(t) * a.proj_stride * 4;
        const uint64_t e = replay_entry(a, h, origin, d + t);
#pragma unroll 1
        for (uint32_t i = tv; i < kConv; i += 256) {
            const uint32_t c = channel(a.nh, h, i);
            const float4 wc = VJ_GLOBAL_PTR(const float4, a.conv_w)[c];
            const float now = VJ_GLOBAL_PTR(const float, u)[c];
            const auto past = [&](uint32_t delta) {
                if (t >= delta) return VJ_GLOBAL_PTR(const float, u - uint64_t(delta) * a.proj_stride * 4)[c];
                return pos < delta ? 0.f : VJ_GLOBAL_PTR(const float, a.conv_ring)[((pos - delta) & 7u) * ch + c];
            };
            float v = wc.w * now;
            v = fmaf(wc.z, past(1), v);
            v = fmaf(wc.y, past(2), v);
            v = fmaf(wc.x, past(3), v);
            y[i] = v * sigm(v);
            if (!group) VJ_GLOBAL_PTR(float, a.conv_ring)[(pos & 7u) * ch + c] = now;
        }
        __syncthreads();
        replay_norm(tv, y, scratch);
        __syncthreads();
        const uint64_t logits = a.rec + uint64_t(t * a.nh + h) * 16;
        const float g = decay_of(a, h, *VJ_GLOBAL_PTR(const float, logits));
        if (!group) {
            VJ_GLOBAL_PTR(float, e)[tv] = y[128 + tv];
            if (tv < 128) VJ_GLOBAL_PTR(float, e)[256 + tv] = y[384 + tv];
            if (!tv) VJ_GLOBAL_PTR(float, e)[576] = g;
        }
        const uint32_t r = group * 16 + (tv >> 4), c = (tv & 15u) * 8;
#pragma unroll
        for (unsigned j = 0; j < 3; ++j) {
            const float* k = y + (j + 1) * 128 + c;
            float pred = 0;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) pred = fmaf(s[i], k[i], pred);
            const float gj = j ? 1.f : g;
            const float beta = sigm(VJ_GLOBAL_PTR(const float, logits)[j + 1]);
            const float dv = beta * (y[512 + j * 64 + r] - gj * replay_sum(pred, tv));
            if (!c) VJ_GLOBAL_PTR(float, e)[384 + j * 64 + r] = dv;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) s[i] = fmaf(dv, k[i], gj * s[i]);
        }
        const uint32_t end = d + t + 1;
        if (!(end & 15u)) store_state<2>(a, r * 128 + c, h, origin + ((end >> 4) & 1u), s);
        float o = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) o = fmaf(s[i], y[c + i], o);
        o = replay_sum(o, tv);
        if (!c) {
            const float z = VJ_GLOBAL_PTR(const float, u)[ch + h * 64 + r];
            VJ_GLOBAL_PTR(float, a.out)[t * a.out_stride + h * 64 + r] = o * (z * sigm(z));
        }
        __syncthreads();
    }
    uint32_t drain = a.m; VJ_OPAQUE_S(drain);
    if (!drain) store_state<2>(a, row * 128 + c0, h, origin + 6, s);
}
}
#if defined(VJ_M5N_GDP_CPU_EMU)
static void vj_m5n_gdp_replay(const vegajet::m5n::GdpReplayKA& k) {
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(40)))
void vj_m5n_gdp_replay(const vegajet::m5n::GdpReplayKA) {
    const auto& k = *(const __attribute__((address_space(4))) vegajet::m5n::GdpReplayKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const auto run = *(const vegajet::m5n::GdpReplayRun*)&k.runs[blockIdx.z];
    auto a = *(const vegajet::m5n::GdpKA*)&k.g;
    a.pos = run.pos;
    a.m = run.count;
    a.proj += uint64_t(run.first) * a.proj_stride * 4u;
    a.out += uint64_t(run.first) * a.out_stride * 4u;
    a.rec += uint64_t(run.first) * a.nh * 16u;
    a.conv_ring += uint64_t(run.lane) * (8u * a.nh * 704u * 4u);
    a.s_ring += uint64_t(run.lane) * (8u * a.nh * 64u * 128u * 4u);
    vjm5ngdp::replay_step(a, run.origin, blockIdx.x, blockIdx.y);
}
