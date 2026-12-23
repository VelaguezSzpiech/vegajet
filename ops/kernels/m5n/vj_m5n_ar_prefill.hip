// SPDX-License-Identifier: AGPL-3.0-only
// Vectorized uint4 FP16 BAR0 prefill all-reduce kernels for 3x MI50 (gfx906):
//   1. vj_m5n_ar_push_f16          : split-phase non-blocking BAR0 push (<=32 tiles, uint4 bursts, token-aligned)
//   2. vj_m5n_ar_recv_writemix_q8  : fused BAR0 poll + FP16 sum + wide-residual write + RMSNorm + Q8 quant
//   3. vj_m5n_ar_recv_latnorm_q8   : fused BAR0 poll + FP16 sum + latent RMSNorm + 256-col shard Q8 quant
//   4. vj_m5n_ar_rsag_f16          : single-launch 50/0/50 asymmetric Reduce-Scatter + All-Gather (<=32 tiles, uint4)
//   5. vj_m5n_ar_recv_f16          : standalone recv for dump/debug or non-fused paths
//
// Safety protocol (bar0-tp3.md):
//   - COH-WC uncached inbox + UC flags (64 B padded), strictly <= 32 tiles (<= 40 law).
//   - Publisher: nontemporal uint4 stores -> s_waitcnt vmcnt(0) -> __syncthreads() -> __threadfence_system() -> release flag.
//   - Receiver: poll (int32_t)(seen - seq) >= 0 with glc slc, 2s timeout + latched sticky abort broadcast via LDS,
//     buffer_wbinvl1_vol before reading peer payload, exact rank-order (r0+r1)+r2 sum rounded to FP16 so all ranks match bit-for-bit.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "ops/kernels/vj_wave_reduce.hiph"
#include "ops/kernels/m5n/vj_m5n_ar_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/m5n/m5n_dev.hiph"

namespace vegajet::m5n {

#define AR_DEV __device__ __forceinline__

namespace {

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

AR_DEV float clamp_f16(float x) { return fmaxf(fminf(x, 65504.0f), -65504.0f); }

AR_DEV uint32_t pack_h2(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(clamp_f16(a), clamp_f16(b)));
    return __builtin_bit_cast(uint32_t, h);
}

AR_DEV float2 unpack_h2(uint32_t u) {
    return __half22float2(__builtin_bit_cast(__half2, u));
}

AR_DEV u32x4 pack_u4_f16(const float* p) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
    return u32x4{pack_h2(v0.x, v0.y), pack_h2(v0.z, v0.w), pack_h2(v1.x, v1.y), pack_h2(v1.z, v1.w)};
}

AR_DEV u32x4* inbox_slot(void* base, uint32_t bank, uint32_t sender) {
    return static_cast<u32x4*>(base) + size_t(bank * kPArRanks + sender) * kPArCapU4;
}

AR_DEV uint32_t* flag_ptr(uint32_t* base, uint32_t bank, uint32_t sender, uint32_t tile) {
    return base + ((size_t(bank) * kPArRanks + sender) * kPArMaxTiles + tile) * 16u;
}

// Poll one peer's flag with 2s timeout + sticky abort check.
// Uses __hip_atomic_load with SYSTEM acquire scope (emits glc global_load_dword + buffer_wbinvl1_vol, zero inline asm).
AR_DEV uint32_t poll_one(const uint32_t* f, uint32_t target_seq, uint32_t* status) {
    if (__atomic_load_n(status, __ATOMIC_RELAXED)) return 1u;
    const uint64_t start = __builtin_amdgcn_s_memrealtime();  // 25 MHz on gfx906
    for (;;) {
        const uint32_t seen = __hip_atomic_load(const_cast<uint32_t*>(f), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (static_cast<int32_t>(seen - target_seq) >= 0) return 0u;
        const uint64_t waited = __builtin_amdgcn_s_memrealtime() - start;
        if (waited > 50000000ull || (waited > 1250ull && __atomic_load_n(status, __ATOMIC_RELAXED))) {
            __atomic_store_n(status, 1u, __ATOMIC_RELAXED);
            return 1u;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

AR_DEV void publish_flag(uint32_t* f, uint32_t seq) {
    __hip_atomic_store(f, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

AR_DEV void acquire_inboxes() {
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
}

AR_DEV float wave_add64(float v) { return vjred::sum64_dpp(v); }

// Quantize 3 elements per thread (1024 threads -> 3072 elems: e=0..2 -> tid + e*1024).
// Half-waves of 32 lanes align exactly with 32-element Q8 blocks!
AR_DEV void quant_store_3x1024(const float (&v)[3], uint32_t tid, int8_t* out_q, float* out_s, uint32_t row_idx) {
    const uint32_t lane32 = tid & 31u;
    const uint32_t blk_base = tid >> 5;  // 0..31 within each 1024-element slab
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const float val = v[e];
        const float amax = vjred::max32_dpp(fabsf(val));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(val * inv))) & 255u;
        w |= __shfl_xor(w << 8, 1, 64);
        w |= __shfl_xor(w << 16, 2, 64);
        const uint32_t col = e * 1024u + tid;
        if ((lane32 & 3u) == 0u)
            *reinterpret_cast<uint32_t*>(out_q + size_t(row_idx) * kMixDim + col) = w;
        if (lane32 == 0u)
            out_s[size_t(row_idx) * (kMixDim / 32u) + e * 32u + blk_base] = sc;
    }
}

}  // namespace

// 1. Split-phase non-blocking BAR0 push (token-aligned tiles: tile c pushes all tokens t with (t & 31) == c).
// Grid: min(M, 32), block: 256. row_elems is 3072 (u_mix) or 768 (u_lat), multiple of 8.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_ar_push_f16(const ArPrefillKA a, const uint32_t M, const uint32_t row_elems) {
    const uint32_t tid = threadIdx.x, c = blockIdx.x, bank = a.seq & 3u;
    const uint32_t row_u4 = row_elems >> 3;  // 384 (3072) or 96 (768)
    const uint32_t p0 = (a.me == 0u) ? 1u : 0u;
    const uint32_t p1 = (a.me == 2u) ? 1u : 2u;
    u32x4* dst0 = inbox_slot(a.inbox[p0], bank, a.me);
    u32x4* dst1 = inbox_slot(a.inbox[p1], bank, a.me);

    for (uint32_t t = c; t < M; t += kPArMaxTiles) {
        const float* src = a.x + size_t(t) * row_elems;
        const size_t base = size_t(t) * row_u4;
        for (uint32_t j = tid; j < row_u4; j += 256u) {
            const u32x4 pk = pack_u4_f16(src + j * 8u);
            __builtin_nontemporal_store(pk, dst0 + base + j);
            __builtin_nontemporal_store(pk, dst1 + base + j);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        publish_flag(flag_ptr(a.flags[p0], bank, a.me, c), a.seq);
        publish_flag(flag_ptr(a.flags[p1], bank, a.me, c), a.seq);
    }
}

// 2. Fused BAR0 recv (for u_mix pushed with ar.seq) + wide-residual write + up to 2 RMSNorm reads with optional FP32 & Q8 out.
// Grid: M, block: 1024 (one WG per token). Polls tile (t & 31) — already arrived while MoE ran!
extern "C" __global__ __launch_bounds__(1024)
void vj_m5n_ar_recv_writemix_q8(const ArRecvWriteMixKA ka) {
    constexpr uint32_t E = kMixDim / 1024u;  // 3
    __shared__ uint32_t late;
    __shared__ float part[2][16];
    const uint32_t tid = threadIdx.x, t = blockIdx.x, c = t & 31u;
    const uint32_t bank = ka.ar.seq & 3u;
    const uint32_t p0 = (ka.ar.me == 0u) ? 1u : 0u;
    const uint32_t p1 = (ka.ar.me == 2u) ? 1u : 2u;

    if (tid == 0u) {
        uint32_t l = poll_one(flag_ptr(ka.ar.flags[ka.ar.me], bank, p0, c), ka.ar.seq, ka.ar.status);
        if (!l) l = poll_one(flag_ptr(ka.ar.flags[ka.ar.me], bank, p1, c), ka.ar.seq, ka.ar.status);
        late = l;
    }
    __syncthreads();
    if (late) return;
    acquire_inboxes();

    const size_t row = size_t(t) * kMixDim;
    const size_t u4_row = size_t(t) * (kMixDim >> 3);
    const uint16_t* in0 = reinterpret_cast<const uint16_t*>(inbox_slot(ka.ar.inbox[ka.ar.me], bank, p0) + u4_row);
    const uint16_t* in1 = reinterpret_cast<const uint16_t*>(inbox_slot(ka.ar.inbox[ka.ar.me], bank, p1) + u4_row);
    const float* u_loc = ka.ar.x + row;
    float* S = ka.wm.s + 3u * row;
    const bool one = ka.wm.nreads > 0u, two = ka.wm.nreads > 1u;

    float st[E][3], u[E], g0[E], g1[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t i = tid + e * 1024u;
#pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) st[e][s] = S[s * kMixDim + i];
        // Round local u through FP16 and sum in strict rank order (r0 + r1) + r2 so all 3 ranks are bit-identical.
        const float vl = __half2float(__float2half_rn(clamp_f16(u_loc[i])));
        const float vp0 = __half2float(__ushort_as_half(__builtin_nontemporal_load(in0 + i)));
        const float vp1 = __half2float(__ushort_as_half(__builtin_nontemporal_load(in1 + i)));
        const float r0 = (ka.ar.me == 0u) ? vl : vp0;
        const float r1 = (ka.ar.me == 1u) ? vl : ((ka.ar.me == 0u) ? vp0 : vp1);
        const float r2 = (ka.ar.me == 2u) ? vl : vp1;
        u[e] = (r0 + r1) + r2;
        g0[e] = one ? ka.wm.read[0].gamma[i] : 0.0f;
        g1[e] = two ? ka.wm.read[1].gamma[i] : 0.0f;
    }

    float v0[E], v1[E], q0 = 0.0f, q1 = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t i = tid + e * 1024u;
        if (ka.wm.u != nullptr) ka.ar.x[row + i] = u[e];  // also store summed u when requested (e.g. dump)
#pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) {
            st[e][s] = st[e][s] * ka.wm.keep[s] + ka.wm.write[s] * u[e];
            S[s * kMixDim + i] = st[e][s];
        }
        v0[e] = ka.wm.read[0].g[0] * st[e][0] + ka.wm.read[0].g[1] * st[e][1] + ka.wm.read[0].g[2] * st[e][2];
        v1[e] = ka.wm.read[1].g[0] * st[e][0] + ka.wm.read[1].g[1] * st[e][1] + ka.wm.read[1].g[2] * st[e][2];
        q0 += v0[e] * v0[e];
        q1 += v1[e] * v1[e];
    }
    if (!one) return;
    q0 = wave_add64(q0);
    q1 = wave_add64(q1);
    if ((tid & 63u) == 0u) { part[0][tid >> 6] = q0; part[1][tid >> 6] = q1; }
    __syncthreads();
    q0 = q1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 16u; ++w) { q0 += part[0][w]; q1 += part[1][w]; }
    const float k0 = rsqrtf(q0 / float(kMixDim) + ka.wm.eps);
    const float k1 = rsqrtf(q1 / float(kMixDim) + ka.wm.eps);

    float o0[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        o0[e] = v0[e] * k0 * g0[e];
        if (ka.wm.read[0].out_f) ka.wm.read[0].out_f[row + tid + e * 1024u] = o0[e];
    }
    if (ka.wm.read[0].out_q) quant_store_3x1024(o0, tid, ka.wm.read[0].out_q, ka.wm.read[0].out_s, t);

    if (!two) return;
    float o1[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        o1[e] = v1[e] * k1 * g1[e];
        if (ka.wm.read[1].out_f) ka.wm.read[1].out_f[row + tid + e * 1024u] = o1[e];
    }
    if (ka.wm.read[1].out_q) quant_store_3x1024(o1, tid, ka.wm.read[1].out_q, ka.wm.read[1].out_s, t);
}

// 3. Fused BAR0 recv (for u_lat[M][768]) + RMSNorm * routed_norm + Q8 quant of this rank's 256-col shard!
// Grid: M, block: 256. Each thread owns 3 elements (tid, tid+256, tid+512).
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_ar_recv_latnorm_q8(const ArRecvLatNormQ8KA ka) {
    __shared__ uint32_t late;
    __shared__ float sq[4];
    const uint32_t tid = threadIdx.x, t = blockIdx.x, c = t & 31u;
    const uint32_t bank = ka.ar.seq & 3u;
    const uint32_t p0 = (ka.ar.me == 0u) ? 1u : 0u;
    const uint32_t p1 = (ka.ar.me == 2u) ? 1u : 2u;

    if (tid == 0u) {
        uint32_t l = poll_one(flag_ptr(ka.ar.flags[ka.ar.me], bank, p0, c), ka.ar.seq, ka.ar.status);
        if (!l) l = poll_one(flag_ptr(ka.ar.flags[ka.ar.me], bank, p1, c), ka.ar.seq, ka.ar.status);
        late = l;
    }
    __syncthreads();
    if (late) return;
    acquire_inboxes();

    const size_t row = size_t(t) * 768u;
    const size_t u4_row = size_t(t) * 96u;
    const uint16_t* in0 = reinterpret_cast<const uint16_t*>(inbox_slot(ka.ar.inbox[ka.ar.me], bank, p0) + u4_row);
    const uint16_t* in1 = reinterpret_cast<const uint16_t*>(inbox_slot(ka.ar.inbox[ka.ar.me], bank, p1) + u4_row);
    const float* u_loc = ka.ar.x + row;

    float v[3];
    float s = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 256u + tid;
        const float vl = __half2float(__float2half_rn(clamp_f16(u_loc[i])));
        const float vp0 = __half2float(__ushort_as_half(__builtin_nontemporal_load(in0 + i)));
        const float vp1 = __half2float(__ushort_as_half(__builtin_nontemporal_load(in1 + i)));
        const float r0 = (ka.ar.me == 0u) ? vl : vp0;
        const float r1 = (ka.ar.me == 1u) ? vl : ((ka.ar.me == 0u) ? vp0 : vp1);
        const float r2 = (ka.ar.me == 2u) ? vl : vp1;
        const float sum = (r0 + r1) + r2;
        if (ka.out_f) ka.ar.x[row + i] = sum;  // preserve summed latent for dump tap
        v[e] = sum;
        s += sum * sum;
    }
    s = wave_add64(s);
    if ((tid & 63u) == 0u) sq[tid >> 6] = s;
    __syncthreads();
    const float inv = rsqrtf(((sq[0] + sq[1]) + (sq[2] + sq[3])) * (1.0f / 768.0f) + ka.eps);

    if (ka.out_f) {
#pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            const uint32_t i = e * 256u + tid;
            ka.out_f[row + i] = v[e] * inv * ka.gamma[i];
        }
    }

    // Quantize this rank's 256-col shard (e = src_col / 256 in {0, 1, 2}) directly into out_q[:, dst_col..dst_col+255]!
    const uint32_t my_e = ka.src_col >> 8;
    const float my_v = (my_e == 0u ? v[0] : (my_e == 1u ? v[1] : v[2])) * inv * ka.gamma[ka.src_col + tid];
    const uint32_t lane32 = tid & 31u;
    const uint32_t blk = tid >> 5;  // 0..7
    const float amax = ::m5n::wave32_max(fabsf(my_v));
    const float sc = amax * (1.0f / 127.0f);
    const float qinv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(my_v * qinv))) & 255u;
    w |= __shfl_xor(w << 8, 1, 64);
    w |= __shfl_xor(w << 16, 2, 64);
    if ((lane32 & 3u) == 0u)
        *reinterpret_cast<uint32_t*>(ka.out_q + size_t(t) * ka.out_stride + ka.dst_col + tid) = w;
    if (lane32 == 0u)
        ka.out_s[size_t(t) * (ka.out_stride >> 5) + (ka.dst_col >> 5) + blk] = sc;
}

// 4. Single-launch 50/0/50 Asymmetric Reduce-Scatter + All-Gather (FP16 uint4, <= 32 tiles).
// Grid: ntiles (even, <= 32), block: 256. Uses seq for Phase 1, seq+1 for Phase 2.
// Bottleneck x8 rank (slow_rank) owns 0 tiles -> sends 1.0*N in P1 and receives 1.0*N in P2 (full-duplex!).
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_ar_rsag_f16(const ArPrefillKA a) {
    __shared__ uint32_t late;
    const uint32_t tid = threadIdx.x, c = blockIdx.x;
    const uint32_t nvec = a.count >> 3;
    const uint32_t per = (nvec + a.ntiles - 1u) / a.ntiles;
    const uint32_t v0 = c * per;
    const uint32_t v1 = (v0 + per < nvec) ? (v0 + per) : nvec;

    const uint32_t owner0 = (a.slow_rank == 0u) ? 1u : 0u;
    const uint32_t owner1 = (a.slow_rank == 2u) ? 1u : 2u;
    const uint32_t owner = (c & 1u) ? owner1 : owner0;

    const uint32_t seq1 = a.seq, seq2 = a.seq + 1u;
    const uint32_t bank1 = seq1 & 3u, bank2 = seq2 & 3u;

    if (a.me != owner) {
        // Phase 1: push my tile slice to owner's bank1 inbox.
        u32x4* dst = inbox_slot(a.inbox[owner], bank1, a.me);
        for (uint32_t j = v0 + tid; j < v1; j += 256u) {
            const u32x4 pk = pack_u4_f16(a.x + size_t(j) * 8u);
            __builtin_nontemporal_store(pk, dst + j);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (tid == 0u) {
            __threadfence_system();
            publish_flag(flag_ptr(a.flags[owner], bank1, a.me, c), seq1);
            // Phase 2: wait for owner's summed tile in bank2.
            late = poll_one(flag_ptr(a.flags[a.me], bank2, owner, c), seq2, a.status);
        }
        __syncthreads();
        if (late) return;
        acquire_inboxes();
        const u32x4* src = inbox_slot(a.inbox[a.me], bank2, owner);
        for (uint32_t j = v0 + tid; j < v1; j += 256u) {
            const u32x4 pk = __builtin_nontemporal_load(src + j);
            const float2 f0 = unpack_h2(pk[0]), f1 = unpack_h2(pk[1]), f2 = unpack_h2(pk[2]), f3 = unpack_h2(pk[3]);
            float* out = a.x + size_t(j) * 8u;
            *reinterpret_cast<float4*>(out) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(out + 4u) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    } else {
        // Owner: wait for both peers' Phase-1 flags for tile c.
        const uint32_t p0 = (a.me == 0u) ? 1u : 0u;
        const uint32_t p1 = (a.me == 2u) ? 1u : 2u;
        if (tid == 0u) {
            uint32_t l = poll_one(flag_ptr(a.flags[a.me], bank1, p0, c), seq1, a.status);
            if (!l) l = poll_one(flag_ptr(a.flags[a.me], bank1, p1, c), seq1, a.status);
            late = l;
        }
        __syncthreads();
        if (late) return;
        acquire_inboxes();
        const u32x4* in0 = inbox_slot(a.inbox[a.me], bank1, p0);
        const u32x4* in1 = inbox_slot(a.inbox[a.me], bank1, p1);
        u32x4* dst0 = inbox_slot(a.inbox[p0], bank2, a.me);
        u32x4* dst1 = inbox_slot(a.inbox[p1], bank2, a.me);

        auto sum_pair = [&](uint32_t ul, uint32_t u0, uint32_t u1, float2& out_f) -> uint32_t {
            const float2 fl = unpack_h2(ul), f0 = unpack_h2(u0), f1 = unpack_h2(u1);
            const float2 r0 = (a.me == 0u) ? fl : f0;
            const float2 r1 = (a.me == 1u) ? fl : ((a.me == 0u) ? f0 : f1);
            const float2 r2 = (a.me == 2u) ? fl : f1;
            const uint32_t pk = pack_h2((r0.x + r1.x) + r2.x, (r0.y + r1.y) + r2.y);
            out_f = unpack_h2(pk);  // round owner locally to exact same FP16 value sent to peers!
            return pk;
        };

        for (uint32_t j = v0 + tid; j < v1; j += 256u) {
            float* xp = a.x + size_t(j) * 8u;
            const u32x4 ul = pack_u4_f16(xp);
            const u32x4 u0 = __builtin_nontemporal_load(in0 + j);
            const u32x4 u1 = __builtin_nontemporal_load(in1 + j);
            float2 o0, o1, o2, o3;
            const u32x4 res = u32x4{sum_pair(ul[0], u0[0], u1[0], o0), sum_pair(ul[1], u0[1], u1[1], o1),
                                    sum_pair(ul[2], u0[2], u1[2], o2), sum_pair(ul[3], u0[3], u1[3], o3)};
            __builtin_nontemporal_store(res, dst0 + j);
            __builtin_nontemporal_store(res, dst1 + j);
            *reinterpret_cast<float4*>(xp) = make_float4(o0.x, o0.y, o1.x, o1.y);
            *reinterpret_cast<float4*>(xp + 4u) = make_float4(o2.x, o2.y, o3.x, o3.y);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (tid == 0u) {
            __threadfence_system();
            publish_flag(flag_ptr(a.flags[p0], bank2, a.me, c), seq2);
            publish_flag(flag_ptr(a.flags[p1], bank2, a.me, c), seq2);
        }
    }
}

// Single-pass 384-thread write_mix_q8 helper reading summed FP16 token `t` from `sm_h[3072]`.
// Reads S[0..2] ONCE, updates S ONCE, buffers v0/v1 in LDS (zero re-reads of S!), normalizes & quantizes 1 or 2 reads.
// Never returns early so callers looping over tokens stay barrier-safe.
AR_DEV void write_mix_q8_384(const ArRsagWriteMixKA& ka, const uint16_t* sm_h, float* sm_v0, float* sm_v1,
                             float (&part)[2][6], uint32_t t, uint32_t tid) {
    const size_t row = size_t(t) * kMixDim;
    float* S = ka.wm.s + 3u * row;
    const bool one = ka.wm.nreads > 0u, two = ka.wm.nreads > 1u;

    float q0 = 0.0f, q1 = 0.0f;
#pragma unroll 1
    for (uint32_t slab = 0u; slab < 8u; ++slab) {
        const uint32_t i = slab * 384u + tid;
        const float u = __half2float(__ushort_as_half(sm_h[i]));
        if (ka.wm.u != nullptr) ka.ar.x[row + i] = u;
        const float s0 = S[0u * kMixDim + i] * ka.wm.keep[0] + ka.wm.write[0] * u;
        const float s1 = S[1u * kMixDim + i] * ka.wm.keep[1] + ka.wm.write[1] * u;
        const float s2 = S[2u * kMixDim + i] * ka.wm.keep[2] + ka.wm.write[2] * u;
        S[0u * kMixDim + i] = s0;
        S[1u * kMixDim + i] = s1;
        S[2u * kMixDim + i] = s2;
        if (one) {
            const float v0 = ka.wm.read[0].g[0] * s0 + ka.wm.read[0].g[1] * s1 + ka.wm.read[0].g[2] * s2;
            sm_v0[i] = v0;
            q0 += v0 * v0;
        }
        if (two) {
            const float v1 = ka.wm.read[1].g[0] * s0 + ka.wm.read[1].g[1] * s1 + ka.wm.read[1].g[2] * s2;
            sm_v1[i] = v1;
            q1 += v1 * v1;
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    if (!one) return;

    q0 = wave_add64(q0);
    q1 = wave_add64(q1);
    if ((tid & 63u) == 0u) {
        part[0][tid >> 6] = q0;
        part[1][tid >> 6] = q1;
    }
    __syncthreads();

    const uint32_t lane32 = tid & 31u;
    const uint32_t blk_in_slab = tid >> 5;  // 0..11 (12 Q8 blocks per 384-elem slab)
#pragma unroll 1
    for (uint32_t rd = 0u; rd < ka.wm.nreads; ++rd) {
        const float tot = (part[rd][0] + part[rd][1]) + (part[rd][2] + part[rd][3]) + (part[rd][4] + part[rd][5]);
        const float inv = rsqrtf(tot * (1.0f / float(kMixDim)) + ka.wm.eps);
        const float* sm_v = (rd == 0u) ? sm_v0 : sm_v1;
        const float* gamma = ka.wm.read[rd].gamma;
        float* out_f = ka.wm.read[rd].out_f;
        int8_t* out_q = ka.wm.read[rd].out_q;
        float* out_s = ka.wm.read[rd].out_s;
#pragma unroll 1
        for (uint32_t slab = 0u; slab < 8u; ++slab) {
            const uint32_t i = slab * 384u + tid;
            const float o = sm_v[i] * inv * gamma[i];
            if (out_f) out_f[row + i] = o;
            if (out_q) {
                const float amax = vjred::max32_dpp(fabsf(o));
                const float sc = amax * (1.0f / 127.0f);
                const float qinv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(o * qinv))) & 255u;
                w |= __shfl_xor(w << 8, 1, 64);
                w |= __shfl_xor(w << 16, 2, 64);
                if ((lane32 & 3u) == 0u) *reinterpret_cast<uint32_t*>(out_q + row + i) = w;
                if (lane32 == 0u) out_s[size_t(t) * (kMixDim / 32u) + slab * 12u + blk_in_slab] = sc;
            }
        }
    }
}

// 5. Wave 4 Full-Duplex Token-Pipelined 50/0/50 Asymmetric FP16 RS+AG + Single-Pass WriteMixQ8!
// Grid: ntiles (1 when M==1, else even <= 8, e.g. 8 for M=32), block: 384 (6 waves/WG == exact kRowU4!).
// Every single thread is 100% active in Phase 1 TX, Phase 2 RX, Owner Sum, AND WriteMix!
// Per-token flag slot t (< 32 <= kPArMaxTiles) overlaps Phase 2 RX directly on Phase 1 TX (full-duplex PCIe!)
// while owners overlap single-pass write_mix_q8 (1 read + 1 write of S!) with peer Phase 1 TX!
extern "C" __global__ __launch_bounds__(384, 3)
void vj_m5n_ar_rsag_writemix_q8(const ArRsagWriteMixKA ka) {
    constexpr uint32_t kRowU4 = kMixDim >> 3;  // 384 == blockDim.x!
    __shared__ uint32_t late;
    __shared__ float part[2][6];
    __shared__ uint16_t sm_h[kMixDim];  //  6,144 B
    __shared__ float sm_v0[kMixDim];    // 12,288 B
    __shared__ float sm_v1[kMixDim];    // 12,288 B -> total 30,772 B (<32 KB, 1 WG/CU across 8 CUs!)

    const ArPrefillKA& a = ka.ar;
    const uint32_t tid = threadIdx.x, c = blockIdx.x, ntiles = a.ntiles;
    const uint32_t owner0 = (a.slow_rank == 0u) ? 1u : 0u;
    const uint32_t owner1 = (a.slow_rank == 2u) ? 1u : 2u;
    const uint32_t owner = (c & 1u) ? owner1 : owner0;
    const uint32_t seq1 = a.seq, seq2 = a.seq + 1u;
    const uint32_t bank1 = seq1 & 3u, bank2 = seq2 & 3u;

    // Non-owner Phase 1: stream all assigned tokens to owner, publishing per-token flag1[t] immediately after each!
    if (a.me != owner) {
        u32x4* dst = inbox_slot(a.inbox[owner], bank1, a.me);
#pragma unroll 1
        for (uint32_t t = c; t < ka.M; t += ntiles) {
            const u32x4 pk = pack_u4_f16(a.x + size_t(t) * kMixDim + tid * 8u);
            __builtin_nontemporal_store(pk, dst + size_t(t) * kRowU4 + tid);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (tid == 0u) {
                __threadfence_system();
                publish_flag(flag_ptr(a.flags[owner], bank1, a.me, t), seq1);
            }
        }
    }

    // Unified per-token receive/reduce + single-pass write_mix_q8 loop.
#pragma unroll 1
    for (uint32_t t = c; t < ka.M; t += ntiles) {
        if (a.me != owner) {
            if (tid == 0u)
                late = poll_one(flag_ptr(a.flags[a.me], bank2, owner, t), seq2, a.status);
            __syncthreads();
            if (late) return;
            acquire_inboxes();
            const u32x4* src = inbox_slot(a.inbox[a.me], bank2, owner);
            reinterpret_cast<u32x4*>(sm_h)[tid] = __builtin_nontemporal_load(src + size_t(t) * kRowU4 + tid);
            __syncthreads();
        } else {
            const uint32_t p0 = (a.me == 0u) ? 1u : 0u;
            const uint32_t p1 = (a.me == 2u) ? 1u : 2u;
            if (tid == 0u) {
                uint32_t l = poll_one(flag_ptr(a.flags[a.me], bank1, p0, t), seq1, a.status);
                if (!l) l = poll_one(flag_ptr(a.flags[a.me], bank1, p1, t), seq1, a.status);
                late = l;
            }
            __syncthreads();
            if (late) return;
            acquire_inboxes();
            const size_t off = size_t(t) * kRowU4 + tid;
            const u32x4* in0 = inbox_slot(a.inbox[a.me], bank1, p0);
            const u32x4* in1 = inbox_slot(a.inbox[a.me], bank1, p1);
            u32x4* dst0 = inbox_slot(a.inbox[p0], bank2, a.me);
            u32x4* dst1 = inbox_slot(a.inbox[p1], bank2, a.me);
            const u32x4 ul = pack_u4_f16(a.x + size_t(t) * kMixDim + tid * 8u);
            const u32x4 u0 = __builtin_nontemporal_load(in0 + off);
            const u32x4 u1 = __builtin_nontemporal_load(in1 + off);
            auto sum_pair = [&](uint32_t xl, uint32_t x0, uint32_t x1) -> uint32_t {
                const float2 fl = unpack_h2(xl), f0 = unpack_h2(x0), f1 = unpack_h2(x1);
                const float2 r0 = (a.me == 0u) ? fl : f0;
                const float2 r1 = (a.me == 1u) ? fl : ((a.me == 0u) ? f0 : f1);
                const float2 r2 = (a.me == 2u) ? fl : f1;
                return pack_h2((r0.x + r1.x) + r2.x, (r0.y + r1.y) + r2.y);
            };
            u32x4 res;
            res[0] = sum_pair(ul[0], u0[0], u1[0]);
            __builtin_amdgcn_sched_barrier(0);
            res[1] = sum_pair(ul[1], u0[1], u1[1]);
            __builtin_amdgcn_sched_barrier(0);
            res[2] = sum_pair(ul[2], u0[2], u1[2]);
            __builtin_amdgcn_sched_barrier(0);
            res[3] = sum_pair(ul[3], u0[3], u1[3]);
            __builtin_nontemporal_store(res, dst0 + off);
            __builtin_nontemporal_store(res, dst1 + off);
            reinterpret_cast<u32x4*>(sm_h)[tid] = res;
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (tid == 0u) {
                __threadfence_system();
                publish_flag(flag_ptr(a.flags[p0], bank2, a.me, t), seq2);
                publish_flag(flag_ptr(a.flags[p1], bank2, a.me, t), seq2);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        write_mix_q8_384(ka, sm_h, sm_v0, sm_v1, part, t, tid);
        if (t + ntiles < ka.M) __syncthreads();
    }
}

}  // namespace vegajet::m5n
