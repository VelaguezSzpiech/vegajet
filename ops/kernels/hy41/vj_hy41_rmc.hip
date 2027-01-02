// SPDX-License-Identifier: AGPL-3.0-only
// RMC v11.0: Full-LDS shared-KV attention core (block = 512, 8 waves, <= 40 VGPR, 0 spill, 3.0 groups/CU = 180 slots):
//   - 1 head/wave ALWAYS (H = 4 for K = 2, H = 2 for K = 3, 4).
//   - Adaptive group order inside kernel (0 ABI change):
//       * gridDim.x <= 180 (fits in 1 wave): CORE-FIRST so reducers land on 2-group CUs without gate/store contention.
//       * gridDim.x > 180 (spills to wave 2): GATE-FIRST so short core groups spill instead of heavy gate groups.
//   - Optimal gate: sp_k4 uses 44 groups (2x rows64k<2>, 15.5 us across 44 CUs); all others use (gate_tiles+1)/2 single-read rows64k<K>.
//   - Preloaded Q9 via SRD in BOTH sparse AND window cores (0 qh loads inside block loop -> eliminates 4.75 us/group qh stall!).
//   - Window KV load: staggered wave-offset 16+4 burst (breaks 4 KB HBM channel collisions, cuts 3 serial waits -> 1-2!).
//   - Window d = 8 RoPE: 4-wide SRD bursts (<= 40 VGPR with Q9 live!).
//   - Branchless-main-loop 2-deep SRD core_finish_512 (emits vmcnt(8) instead of vmcnt(0) -> -1.3 us/reducer!).
// Every row produces the exact bits of one-row vj_hy41_lin_beside.
// Compile with -ffp-contract=off -mllvm -disable-machine-licm.
#define VJ_HY_NO_ENTRY
#define VJ_HY_LIN
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_rm.hpp"
#include "ops/kernels/hy41/vj_hy41_beside.hip"
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"

namespace {
using namespace vegajet::hy41;
using simd::gp;

#ifdef HY41_EMU
#define RMC_ARGS(T, a) const T& rm_k = a
using U4 = uint4;
using SRD = uint64_t;
__device__ __forceinline__ SRD make_srd(uint64_t va) { return va; }
__device__ __forceinline__ float bld_f32(SRD r, uint32_t voff, uint32_t soff) {
    return *gp<const float>(r + uint64_t(voff) + uint64_t(soff));
}
__device__ __forceinline__ uint32_t bld_u16(SRD r, uint32_t voff, uint32_t soff) {
    return *gp<const uint16_t>(r + uint64_t(voff) + uint64_t(soff));
}
__device__ __forceinline__ float bpermute_f32(uint32_t src_lane, float val) {
    uint64_t u = 0; memcpy(&u, &val, 4);
    const uint64_t* b = ::emu::wave_exchange(u);
    float r; memcpy(&r, &b[src_lane], 4); return r;
}
#else
#define RMC_ARGS(T, a) const auto& rm_k = *reinterpret_cast<const T*>(__builtin_amdgcn_kernarg_segment_ptr())
typedef uint32_t U4 __attribute__((ext_vector_type(4)));
using SRD = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ SRD make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(uint32_t(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(uint32_t(va >> 32));
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>((uint64_t(hi) << 32) | lo), short(0), 0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ float bld_f32(SRD r, uint32_t voff, uint32_t soff) {
    return __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, 0u));
}
__device__ __forceinline__ uint32_t bld_u16(SRD r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, soff, 0u);
}
__device__ __forceinline__ float bpermute_f32(uint32_t src_lane, float val) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(int(src_lane << 2), __builtin_bit_cast(int, val)));
}
#endif

__device__ __forceinline__ uint32_t nohoist(uint32_t v) {
#ifndef HY41_EMU
    asm("" : "+v"(v));
#endif
    return v;
}

struct RmcClose {
    uint64_t row, closed;
    uint32_t who, rows;
    static constexpr bool own = false;
    __device__ __forceinline__ bool operator()(uint32_t& pos, uint64_t& rope, uint32_t* word) const {
        const uint32_t base = pos - who, end = kPool - 1u - base % kPool;
        if (end >= rows) return false;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x == 0u) word[0] = __atomic_fetch_add(gp<uint32_t>(closed), 1u, __ATOMIC_RELAXED);
        __syncthreads();
        if (q8s::first_lane(word[0]) != rows - 1u) return false;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (threadIdx.x == 0u) *gp<uint32_t>(closed) = 0u;
        __syncthreads();
        rope = rope - who * row + end * row;
        pos = base + end;
        return true;
    }
};

// Safe 512-thread wrapper of store_role (t < 256 computes exact bits of store_role; all 512 threads hit barriers).
template <class Close> __device__ __forceinline__ void store_role_512(const BesideKA& a, float* lds, const Close& close) {
    float* const ik = lds; float* const pk = lds + 128; float* const part = lds + 256;
    const uint32_t t = threadIdx.x, wave = t >> 6, lane = t & 63u;
    uint32_t pos = a.pos;
    uint64_t pool_rope = a.pool_rope;
    const float x = t < kIdxDim ? gp<const float>(a.ik)[t] : 0.0f;
    float ss = wsum(x * x);
    if (lane == 0u && wave < 4u) part[wave] = ss;
    __syncthreads();
    if (t < kIdxDim) ik[t] = x * rsqrt1((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * gp<const float>(a.k_norm)[t];
    __syncthreads();
    float s = 0.0f;
    if (t < 256u) {
        const uint32_t c = t % kIdxDim;
        const auto w = gp<const float>(a.tr) + (t < kIdxDim ? 0u : kIdxDim * kIdxDim) + c;
        UN for (uint32_t half = 0; half < 2u; ++half) {
            const float own = ik[half * 64u + lane];
#pragma nounroll
            for (uint32_t i = 0; i < 64u; i += 16u) {
                float v[16];
                UN for (uint32_t j = 0; j < 16u; ++j) v[j] = w[(half * 64u + i + j) * kIdxDim];
                __builtin_amdgcn_sched_barrier(0);
                UN for (uint32_t j = 0; j < 16u; ++j) s += v[j] * lane_of(own, i + j);
            }
        }
        gp<uint16_t>(a.raw)[uint64_t(pos % kRawRing) * 256u + t] = f2h(s);
    }
    if (!a.keys || !close(pos, pool_rope, reinterpret_cast<uint32_t*>(part))) return;
    __syncthreads();
    float v = 0.0f;
    if (t < kIdxDim) {
        float gx[4], iv[4], top = -__builtin_inff(), zz = 0.0f;
        UN for (uint32_t k = 0; k < 4u; ++k) {
            const auto r = gp<const uint16_t>(a.raw) + uint64_t((pos - 3u + k) % kRawRing) * 256u;
            iv[k] = h2f(r[t]);
            gx[k] = h2f(r[t + kIdxDim]) + gp<const float>(a.ape)[k * kIdxDim + t];
            top = fmaxf(top, gx[k]);
        }
        UN for (uint32_t k = 0; k < 4u; ++k) { const float e = expf(gx[k] - top); zz += e; v += e * iv[k]; }
        v /= zz;
    }
    ss = wsum(v * v);
    __syncthreads();
    if (lane == 0u && wave < 4u) part[wave] = ss;
    __syncthreads();
    if (t < kIdxDim) pk[t] = v * rsqrt1((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * gp<const float>(a.c_norm)[t];
    __syncthreads();
    float out = t < kIdxDim ? pk[t] : 0.f;
    if (t < kIdxDim && t >= kIdxDim - kRot) {
        const uint32_t i = (t - (kIdxDim - kRot)) / 2u, b = kIdxDim - kRot + 2u * i;
        const auto cs = gp<const float>(pool_rope) + 2u * i;
        out = t & 1u ? pk[b + 1u] * cs[0] + pk[b] * cs[1] : pk[b] * cs[0] - pk[b + 1u] * cs[1];
    }
    const uint64_t tile = key_row(pos / kPool);
    if (t < kIdxDim) gp<float>(a.keys)[tile * kIdxDim + t] = out;
    if (!a.screen) return;
    float peak = wmax(fabsf(out));
    if (!lane && wave < 4u) part[wave] = peak;
    __syncthreads();
    peak = fmaxf(part[0], part[1]);
    const float scale = peak > 0 ? peak / 127.f : 1.f, q = round1(out / scale), d = out - q * scale;
    const float e = wsum(d * d), n = wsum(q * q);
    __syncthreads();
    if (!lane && wave < 2u) { part[wave] = e; part[2u + wave] = n; }
    const uint64_t base = a.screen + tile * kScreenBytes;
    if (t < kIdxDim) gp<int8_t>(base)[t] = int8_t(q);
    __syncthreads();
    if (!t) {
        gp<float>(base)[32] = scale;
        gp<float>(base)[33] = sqrtf(part[0] + part[1]) * 1.00001f + 1e-6f * peak;
        gp<float>(base)[34] = sqrtf(part[2] + part[3]) * scale * 1.00001f;
        gp<float>(base)[35] = 0;
    }
}

// Optimal 8-wave gate:
//   - SPARSE K=3,4: gate_tiles groups (1 tile/CU), splitting rows across the two 4-wave halves (exact 4x12 order, half latency!).
//   - SPARSE K=2 & WINDOW: (gate_tiles+1)/2 groups (2 tiles/CU), single-read rows64k<K>.
template <uint32_t K, bool SPARSE> __device__ __forceinline__ void gate_role_512(const RmCoreKA& rm_k, uint32_t g, float* part) {
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t half = q8s::uniform(wave >> 2), subw = q8s::uniform(wave & 3u), first = subw * 12u;
    const uint64_t y_step = uint64_t(rm_k.gate_y) * 64u;
    float* const p = part + half * 1024u;
    if constexpr (SPARSE && K >= 3u) {
        const uint64_t w_at = rm_k.a.gate_w + (uint64_t(g) * 48u + first) * kQ8sRec;
        if constexpr (K == 4u) {
            float v[2];
            rows64k<2u, kDim, false>(w_at, rm_k.a.x + uint64_t(half * 2u) * (kDim * 4u) + uint64_t(first * 64u) * 4u, 12u, v);
            p[(0u * 4u + subw) * 64u + lane] = v[0];
            p[(1u * 4u + subw) * 64u + lane] = v[1];
            __syncthreads();
            if (subw < 2u) {
                const uint32_t at = subw * 256u + lane, r = half * 2u + subw;
                gp<float>(rm_k.a.gate_y + y_step * r)[g * 64u + lane] = p[at] + p[at + 64u] + p[at + 128u] + p[at + 192u];
            }
        } else {
            if (half == 0u) {
                float v[2];
                rows64k<2u, kDim, false>(w_at, rm_k.a.x + uint64_t(first * 64u) * 4u, 12u, v);
                p[(0u * 4u + subw) * 64u + lane] = v[0];
                p[(1u * 4u + subw) * 64u + lane] = v[1];
            } else {
                float v[1];
                rows64k<1u, kDim, false>(w_at, rm_k.a.x + uint64_t(2u) * (kDim * 4u) + uint64_t(first * 64u) * 4u, 12u, v);
                p[subw * 64u + lane] = v[0];
            }
            __syncthreads();
            if (subw < (half == 0u ? 2u : 1u)) {
                const uint32_t at = subw * 256u + lane, r = half * 2u + subw;
                gp<float>(rm_k.a.gate_y + y_step * r)[g * 64u + lane] = p[at] + p[at + 64u] + p[at + 128u] + p[at + 192u];
            }
        }
    } else {
        uint32_t t;
        if constexpr (K == 4u) {
            const uint32_t sg = rm_k.a.sub >= 2u ? (120u - rm_k.a.gate_tiles) : 0u;
            t = q8s::uniform(g < sg ? (half == 0u ? g : rm_k.a.gate_tiles) : (sg + (g - sg) * 2u + half));
        } else {
            t = q8s::uniform(g * 2u + half);
        }
        if (t < rm_k.a.gate_tiles) {
            const uint64_t w_at = rm_k.a.gate_w + (uint64_t(t) * 48u + first) * kQ8sRec;
            float v[K];
            rows64k<K, kDim, false>(w_at, rm_k.a.x + uint64_t(first * 64u) * 4u, 12u, v);
            UN for (uint32_t r = 0; r < K; ++r) p[(r * 4u + subw) * 64u + lane] = v[r];
        }
        __syncthreads();
        if (t < rm_k.a.gate_tiles && subw < K) {
            const uint32_t at = subw * 256u + lane;
            gp<float>(rm_k.a.gate_y + y_step * subw)[t * 64u + lane] = p[at] + p[at + 64u] + p[at + 128u] + p[at + 192u];
        }
    }
}

// Branchless-main-loop 2-deep SRD-pipelined core_finish_512 (emits vmcnt(8) instead of vmcnt(0)!).
template <uint32_t K> __device__ __forceinline__ void core_finish_512(const RmCoreKA& rm_k, uint32_t c, uint32_t row, uint32_t row_idx, uint32_t h_in, uint32_t h, uint32_t my_rows, uint32_t lane, bool has_row, bool mine, float (&s)[8], float m, float z, Four* lds) {
    const uint32_t my_r = q8s::uniform(has_row ? row_idx : 0u);
    const uint32_t hu = q8s::uniform(h), mru = q8s::uniform(my_rows), ru = q8s::uniform(row);
    constexpr uint32_t kStrideBytes = kBesideStride * 4u;
    const uint64_t part_va = rm_k.a.tmp + uint64_t(rm_k.tmp) * my_r * 64u + uint64_t(hu * mru) * kStrideBytes;
    const auto lat = gp<float>(rm_k.a.lat + uint64_t(rm_k.lat) * my_r * 64u + uint64_t(hu) * kKvRank * 4u) + lane;
    if (mine) {
        if (mru == 1u) {
            const float sink = q8s::cp(rm_k.a.sinks)[hu], t = fmaxf(m, sink), e = simd::expf1(m - t), f = e / (z * e + simd::expf1(sink - t));
            UN for (uint32_t d = 0; d < 8u; ++d) lat[d * 64u] = s[d] * f;
        } else {
            const auto o = gp<float>(part_va + uint64_t(ru) * kStrideBytes);
            UN for (uint32_t d = 0; d < 8u; ++d) o[d * 64u + lane] = s[d];
            if (lane < 2u) o[512u + lane] = lane ? z : m;
        }
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __syncthreads();
    uint32_t* word = reinterpret_cast<uint32_t*>(lds);
    const auto done = gp<uint32_t>(rm_k.a.done + uint64_t(rm_k.done) * my_r * 64u) + q8s::uniform(c);
    if (has_row && h_in == 0u && lane == 0u) {
        word[row_idx] = (ru < mru && mru > 1u) ? __atomic_fetch_add(done, 1u, __ATOMIC_RELAXED) : 0u;
    }
    __syncthreads();
    if (!mine || mru == 1u) return;
    if (q8s::first_lane(word[row_idx]) != mru - 1u) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (h_in == 0u && lane == 0u) *done = 0u;
    const SRD p_srd = make_srd(part_va);
    const float sink = q8s::cp(rm_k.a.sinks)[hu];
    float mt = -__builtin_inff(), zt = 0.f;
    if (lane < mru) {
        const uint32_t l_off = lane * kStrideBytes;
        mt = bld_f32(p_srd, l_off, 512u * 4u);
        zt = bld_f32(p_srd, l_off, 513u * 4u);
    }
    const float t = fmaxf(sink, wmax(mt)), e = simd::expf1(mt - t);
    const float f = e * (1.f / (wsum(zt * e) + simd::expf1(sink - t)));
    UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;
    float p0[8], p1[8];
    const uint32_t l4 = nohoist(lane) << 2;
    UN for (uint32_t d = 0; d < 8u; ++d) p0[d] = bld_f32(p_srd, l4, d * 256u);
    UN for (uint32_t d = 0; d < 8u; ++d) p1[d] = bld_f32(p_srd, l4, kStrideBytes + d * 256u);
    uint32_t rp = 0u;
    // Branchless main loop: always 8 loads in flight while accumulating the other 8 -> vmcnt(8), never vmcnt(0)!
#pragma nounroll
    for (; rp + 3u < mru; rp += 2u) {
        const float w0 = lane_of(f, rp);
        const uint32_t so2 = (rp + 2u) * kStrideBytes;
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w0, p0[d], s[d]);
        UN for (uint32_t d = 0; d < 8u; ++d) p0[d] = bld_f32(p_srd, l4, so2 + d * 256u);
        const float w1 = lane_of(f, rp + 1u);
        const uint32_t so3 = (rp + 3u) * kStrideBytes;
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w1, p1[d], s[d]);
        UN for (uint32_t d = 0; d < 8u; ++d) p1[d] = bld_f32(p_srd, l4, so3 + d * 256u);
    }
    // Tail: 2 or 3 remaining rows (p0 is rp, p1 is rp+1; if rp+2 < mru load into p0 after consuming rp)
    {
        const float w0 = lane_of(f, rp);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w0, p0[d], s[d]);
        if (rp + 2u < mru) {
            const uint32_t so2 = (rp + 2u) * kStrideBytes;
            UN for (uint32_t d = 0; d < 8u; ++d) p0[d] = bld_f32(p_srd, l4, so2 + d * 256u);
        }
        const float w1 = lane_of(f, rp + 1u);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w1, p1[d], s[d]);
        if (rp + 2u < mru) {
            const float w2 = lane_of(f, rp + 2u);
            __builtin_amdgcn_sched_barrier(0);
            UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w2, p0[d], s[d]);
        }
    }
    UN for (uint32_t d = 0; d < 8u; ++d) lat[d * 64u] = s[d];
}

__device__ __forceinline__ void fma4(float q, Four f, float& r0, float& r1, float& r2, float& r3) {
    r0 = fmaf(q, h2f(f.x), r0);
    r1 = fmaf(q, h2f(f.x >> 16), r1);
    r2 = fmaf(q, h2f(f.y), r2);
    r3 = fmaf(q, h2f(f.y >> 16), r3);
}

__device__ __forceinline__ float val4w(Four f, const float (&w)[16], uint32_t b, float v) {
    v = fmaf(w[b + 0u], h2f(f.x), v);
    v = fmaf(w[b + 1u], h2f(f.x >> 16), v);
    v = fmaf(w[b + 2u], h2f(f.y), v);
    v = fmaf(w[b + 3u], h2f(f.y >> 16), v);
    return v;
}

__device__ __forceinline__ Four splice_f0(Four f0, Four f4, uint32_t mx, uint32_t my) {
    return Four{(f0.x & ~mx) | (f4.x & mx), (f0.y & ~my) | (f4.y & my)};
}

struct Q9 { float v[9]; };
__device__ __forceinline__ Q9 load_q9_srd(uint64_t qh_base, uint32_t lane) {
    const SRD q_srd = make_srd(qh_base);
    const uint32_t l4 = nohoist(lane) << 2;
    Q9 qv;
    float a[4], b[4], c[4];
    UN for (uint32_t d = 0; d < 4u; ++d) {
        const uint32_t so = d * 256u;
        a[d] = bld_f32(q_srd, l4, so); b[d] = bld_f32(q_srd, l4, 2048u + so); c[d] = bld_f32(q_srd, l4, 4096u + so);
    }
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t d = 0; d < 4u; ++d) qv.v[d] = a[d] + b[d] + c[d];
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t d = 0; d < 4u; ++d) {
        const uint32_t so = (4u + d) * 256u;
        a[d] = bld_f32(q_srd, l4, so); b[d] = bld_f32(q_srd, l4, 2048u + so); c[d] = bld_f32(q_srd, l4, 4096u + so);
    }
    const float q8 = bld_f32(q_srd, l4, 6144u);
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t d = 0; d < 4u; ++d) qv.v[4u + d] = a[d] + b[d] + c[d];
    qv.v[8] = q8;
    return qv;
}

template <uint32_t K, uint32_t STRIDE>
__device__ __forceinline__ float win_val_1d(const Four* lds, uint32_t off, uint32_t my_delta, const float (&w)[16], float v) {
    Four a = lds[0u * STRIDE + off], b = lds[1u * STRIDE + off];
    __builtin_amdgcn_sched_barrier(0);
    if (my_delta == 0u) {
        v = val4w(a, w, 0u, v); a = lds[2u * STRIDE + off];
        v = val4w(b, w, 4u, v); b = lds[3u * STRIDE + off];
        v = val4w(a, w, 8u, v);
        v = val4w(b, w, 12u, v);
    } else if (my_delta == 1u) {
        v = fmaf(w[0], h2f(a.x >> 16), v); v = fmaf(w[1], h2f(a.y), v);
        v = fmaf(w[2], h2f(a.y >> 16), v); v = fmaf(w[3], h2f(b.x), v);
        a = lds[2u * STRIDE + off];
        v = fmaf(w[4], h2f(b.x >> 16), v); v = fmaf(w[5], h2f(b.y), v);
        v = fmaf(w[6], h2f(b.y >> 16), v); v = fmaf(w[7], h2f(a.x), v);
        b = lds[3u * STRIDE + off];
        v = fmaf(w[8], h2f(a.x >> 16), v); v = fmaf(w[9], h2f(a.y), v);
        v = fmaf(w[10], h2f(a.y >> 16), v); v = fmaf(w[11], h2f(b.x), v);
        a = lds[4u * STRIDE + off];
        v = fmaf(w[12], h2f(b.x >> 16), v); v = fmaf(w[13], h2f(b.y), v);
        v = fmaf(w[14], h2f(b.y >> 16), v); v = fmaf(w[15], h2f(a.x), v);
    } else if constexpr (K >= 3u) {
        if (my_delta == 2u) {
            v = fmaf(w[0], h2f(a.y), v); v = fmaf(w[1], h2f(a.y >> 16), v);
            v = fmaf(w[2], h2f(b.x), v); v = fmaf(w[3], h2f(b.x >> 16), v);
            a = lds[2u * STRIDE + off];
            v = fmaf(w[4], h2f(b.y), v); v = fmaf(w[5], h2f(b.y >> 16), v);
            v = fmaf(w[6], h2f(a.x), v); v = fmaf(w[7], h2f(a.x >> 16), v);
            b = lds[3u * STRIDE + off];
            v = fmaf(w[8], h2f(a.y), v); v = fmaf(w[9], h2f(a.y >> 16), v);
            v = fmaf(w[10], h2f(b.x), v); v = fmaf(w[11], h2f(b.x >> 16), v);
            a = lds[4u * STRIDE + off];
            v = fmaf(w[12], h2f(b.y), v); v = fmaf(w[13], h2f(b.y >> 16), v);
            v = fmaf(w[14], h2f(a.x), v); v = fmaf(w[15], h2f(a.x >> 16), v);
        } else if constexpr (K >= 4u) {
            v = fmaf(w[0], h2f(a.y >> 16), v); v = fmaf(w[1], h2f(b.x), v);
            v = fmaf(w[2], h2f(b.x >> 16), v); v = fmaf(w[3], h2f(b.y), v);
            a = lds[2u * STRIDE + off];
            v = fmaf(w[4], h2f(b.y >> 16), v); v = fmaf(w[5], h2f(a.x), v);
            v = fmaf(w[6], h2f(a.x >> 16), v); v = fmaf(w[7], h2f(a.y), v);
            b = lds[3u * STRIDE + off];
            v = fmaf(w[8], h2f(a.y >> 16), v); v = fmaf(w[9], h2f(b.x), v);
            v = fmaf(w[10], h2f(b.x >> 16), v); v = fmaf(w[11], h2f(b.y), v);
            a = lds[4u * STRIDE + off];
            v = fmaf(w[12], h2f(b.y >> 16), v); v = fmaf(w[13], h2f(a.x), v);
            v = fmaf(w[14], h2f(a.x >> 16), v); v = fmaf(w[15], h2f(a.y), v);
        }
    }
    return v;
}

// Sparse full-LDS core: 1 head/wave, preloaded Q9, single-burst u0/u1/u2 KV load, persistent work-unit loop (<= 180 groups, ZERO wave-2 spillover!).
template <uint32_t K> __device__ __forceinline__ void core_sparse_512(const RmCoreKA& rm_k, uint32_t rank, uint32_t nc_launch, Four* lds) {
    // K=1: a separate selected far-cache region for each token, eight heads per group.
    constexpr uint32_t H = K == 1u ? 8u : K == 2u ? 4u : 2u;
    const uint32_t nh = rm_k.a.nh, chunks = (nh + H - 1u) / H;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t row_idx = q8s::uniform(wave / H), h_in = q8s::uniform(wave % H);
    const bool has_row = row_idx < K;
    const uint32_t my_r = q8s::uniform(has_row ? row_idx : 0u);
    const uint32_t sub = q8s::uniform(rm_k.a.sub), pos0 = q8s::uniform(rm_k.a.pos);
    const uint32_t n_last = q8s::uniform(pos0 + K), blocks_last = q8s::uniform((n_last + kBesideBlock - 1u) / kBesideBlock);
    const uint32_t max_rows = q8s::uniform((blocks_last + sub - 1u) / sub);
    const uint32_t nc_work = q8s::uniform(max_rows * chunks);
    const uint32_t my_n = q8s::uniform(pos0 + my_r + 1u), my_rows = q8s::uniform(((my_n + kBesideBlock - 1u) / kBesideBlock + sub - 1u) / sub);

#pragma nounroll
    for (uint32_t idx = rank; idx < nc_work; idx += nc_launch) {
        if (idx != rank) __syncthreads();
        const uint32_t c = q8s::uniform(idx % chunks), row = q8s::uniform(idx / chunks);
        const uint32_t h = q8s::uniform(c * H + h_in);
        const uint32_t from = q8s::uniform(row * sub), to_all = q8s::uniform(from + sub < blocks_last ? from + sub : blocks_last);
        const bool mine = q8s::uniform(uint32_t(has_row && h < nh && row < my_rows)) != 0u;

        Q9 qv{};
        if (mine) qv = load_q9_srd(rm_k.a.qh + uint64_t(q8s::uniform(rm_k.qh * my_r * 16u + h * kLinRow)) * 4u, lane);
        float s[8], m = -__builtin_inff(), z = 0.f;
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;

#pragma nounroll
        for (uint32_t b = from; b < to_all; ++b) {
            const uint32_t pw = q8s::uniform(wave >> 1), ph = q8s::uniform(wave & 1u);
            const uint32_t start = q8s::uniform(b * kBesideBlock + pw * 4u);
            const uint32_t p = q8s::uniform(start < n_last ? start / 4u : 0u);
            const bool do_b = q8s::uniform(uint32_t(mine && b * kBesideBlock < my_n)) != 0u;

            if (b != from) __syncthreads();
            {
                const uint32_t lx = nohoist(lane);
                const uint64_t cbase = rm_k.a.cache + uint64_t(p) * (kKvRow * kPool * 2u) + uint64_t(ph * 144u) * 16u;
                U4* const lds4 = reinterpret_cast<U4*>(lds) + pw * 288u + ph * 144u;
                const U4 u0 = gp<const U4>(cbase)[lx];
                const U4 u1 = gp<const U4>(cbase + 1024u)[lx];
                const U4 u2 = lx < 16u ? gp<const U4>(cbase + 2048u)[lx] : U4{0u, 0u, 0u, 0u};
                __builtin_amdgcn_sched_barrier(0);
                lds4[lx] = u0;
                lds4[64u + lx] = u1;
                if (lx < 16u) lds4[128u + lx] = u2;
            }
            __syncthreads();

            if (do_b) {
                float r[16];
                UN for (uint32_t i = 0; i < 16u; ++i) r[i] = 0.f;
                UN for (uint32_t d = 0; d < 9u; ++d) {
                    const uint32_t off = d * 64u + lane;
                    const float q = qv.v[d];
                    Four f0 = lds[0u * kKvRow + off];
                    __builtin_amdgcn_sched_barrier(0);
                    fma4(q, f0, r[0], r[1], r[2], r[3]);
                    __builtin_amdgcn_sched_barrier(0);
                    f0 = lds[1u * kKvRow + off];
                    __builtin_amdgcn_sched_barrier(0);
                    fma4(q, f0, r[4], r[5], r[6], r[7]);
                    __builtin_amdgcn_sched_barrier(0);
                    f0 = lds[2u * kKvRow + off];
                    __builtin_amdgcn_sched_barrier(0);
                    fma4(q, f0, r[8], r[9], r[10], r[11]);
                    __builtin_amdgcn_sched_barrier(0);
                    f0 = lds[3u * kKvRow + off];
                    __builtin_amdgcn_sched_barrier(0);
                    fma4(q, f0, r[12], r[13], r[14], r[15]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                float x = gather16(r, lane) * 0.0625f;
                const uint32_t ll = nohoist(lane);
                x = b * kBesideBlock + (ll & 15u) < my_n ? x : -__builtin_inff();
                const float top = wmax(x), mn = lane_of(fmaxf(m, top), 0u);
                const float e = simd::expf1(x - mn);
                float zn = e + flip<8>(e); zn += flip<4>(zn); zn += flip<2>(zn); zn += flip<1>(zn);
                const float keep = lane_of(simd::expf1(m - mn), 0u);
                z = lane_of(z * keep + zn, 0u);
                m = mn;
                float w16[16];
                UN for (uint32_t i = 0; i < 16u; ++i) w16[i] = lane_of(e, i);
                __builtin_amdgcn_sched_barrier(0);
                UN for (uint32_t d = 0; d < 8u; ++d) {
                    const uint32_t off = d * 64u + lane;
                    Four f0 = lds[0u * kKvRow + off], f1 = lds[1u * kKvRow + off];
                    float v = s[d] * keep;
                    __builtin_amdgcn_sched_barrier(0);
                    v = val4w(f0, w16, 0u, v); f0 = lds[2u * kKvRow + off];
                    v = val4w(f1, w16, 4u, v); f1 = lds[3u * kKvRow + off];
                    v = val4w(f0, w16, 8u, v);
                    v = val4w(f1, w16, 12u, v);
                    s[d] = v;
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        core_finish_512<K>(rm_k, c, row, row_idx, h_in, h, my_rows, lane, has_row, mine, s, m, z, lds);
    }
}

__device__ __forceinline__ uint32_t f2u_s(float f) { return q8s::uniform(__builtin_bit_cast(uint32_t, f)); }
__device__ __forceinline__ float u2f_s(uint32_t u) { return __builtin_bit_cast(float, u); }

// Window full-LDS core: 1 head/wave, 12+8 KV burst, double-buffered LDS score, 8-wide d=8 RoPE, persistent work-unit loop (<= 180 groups!).
template <uint32_t K> __device__ __forceinline__ void core_window_512(const RmCoreKA& rm_k, uint32_t rank, uint32_t nc_launch, Four* lds) {
    constexpr uint32_t H = K == 2u ? 4u : 2u;
    const uint32_t nh = rm_k.a.nh, chunks = (nh + H - 1u) / H;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t row_idx = q8s::uniform(wave / H), h_in = q8s::uniform(wave % H);
    const bool has_row = row_idx < K;
    const uint32_t my_r = q8s::uniform(has_row ? row_idx : 0u);
    const uint32_t sub = q8s::uniform(rm_k.a.sub), pos0 = q8s::uniform(rm_k.a.pos);
    const uint32_t first0 = q8s::uniform(pos0 >= kWindow ? pos0 + 1u - kWindow : 0u);
    const uint32_t pos_last = q8s::uniform(pos0 + K - 1u);
    const uint32_t n_last = q8s::uniform(pos_last >= kWindow ? kWindow : pos_last + 1u);
    const uint32_t blocks_last = q8s::uniform((n_last + kBesideBlock - 1u) / kBesideBlock);
    const uint32_t max_rows = q8s::uniform((blocks_last + sub - 1u) / sub);
    const uint32_t nc_work = q8s::uniform(max_rows * chunks);
    const uint32_t my_pos = q8s::uniform(pos0 + my_r);
    const uint32_t my_first = q8s::uniform(my_pos >= kWindow ? my_pos + 1u - kWindow : 0u);
    const uint32_t my_delta = q8s::uniform(my_first - first0);
    const uint32_t my_n = q8s::uniform(my_pos + 1u - my_first);
    const uint32_t my_rows = q8s::uniform(((my_n + kBesideBlock - 1u) / kBesideBlock + sub - 1u) / sub);
    const uint32_t wmeta = q8s::uniform(my_r | (my_delta << 4) | (my_rows << 8) | (chunks << 16));
    const uint32_t wmeta2 = q8s::uniform(nh | (sub << 6) | (blocks_last << 12));

#pragma nounroll
    for (uint32_t idx = rank; idx < nc_work; idx += nc_launch) {
        if (idx != rank) __syncthreads();
        const uint32_t ch_b = q8s::uniform(wmeta >> 16);
        const uint32_t mr_b = q8s::uniform(wmeta & 15u);
        const uint32_t md_b = q8s::uniform((wmeta >> 4) & 15u);
        const uint32_t mrows_b = q8s::uniform((wmeta >> 8) & 255u);
        const uint32_t nh_b = q8s::uniform(wmeta2 & 63u);
        const uint32_t sub_b = q8s::uniform((wmeta2 >> 6) & 63u);
        const uint32_t blk_b = q8s::uniform((wmeta2 >> 12) & 63u);
        const uint32_t c = q8s::uniform(idx % ch_b), row = q8s::uniform(idx / ch_b);
        const uint32_t h = q8s::uniform(c * H + h_in);
        const uint32_t from = q8s::uniform(row * sub_b), to_all = q8s::uniform(from + sub_b < blk_b ? from + sub_b : blk_b);
        const bool mine = q8s::uniform(uint32_t(has_row && h < nh_b && row < mrows_b)) != 0u;
        const uint32_t mx = q8s::uniform(md_b == 0u ? 0u : (md_b == 1u ? 0x0000ffffu : 0xffffffffu));
        const uint32_t my = q8s::uniform(md_b < 3u ? 0u : 0x0000ffffu);
        const SRD q_srd = make_srd(rm_k.a.qh + uint64_t(q8s::uniform(rm_k.qh * mr_b * 16u + h * kLinRow)) * 4u);
        float s[8];
        uint32_t mu = 0xff800000u, zu = 0u;
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;

#pragma nounroll
        for (uint32_t b = from; b < to_all; ++b) {
            const uint32_t base_t = q8s::uniform(b * kBesideBlock);
            const bool do_b = q8s::uniform(uint32_t(mine && base_t < my_n)) != 0u;

            if (b != from) __syncthreads();
            {
                const SRD c_srd = make_srd(rm_k.a.cache);
                const uint32_t l2 = nohoist(lane) << 1, d_bytes = wave * 128u;
                Four* const lds_w = lds + wave * 64u;
                uint32_t hv[16];
                UN for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t p = q8s::uniform((first0 + base_t + j <= pos_last ? first0 + base_t + j : first0) % kWindowRing);
                    hv[j] = bld_u16(c_srd, l2, p * kCacheRowBytes + d_bytes);
                }
                __builtin_amdgcn_sched_barrier(0);
                lds_w[0u * 512u + lane] = Four{hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16)};
                UN for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t p = q8s::uniform((first0 + base_t + 16u + j <= pos_last ? first0 + base_t + 16u + j : first0) % kWindowRing);
                    hv[j] = bld_u16(c_srd, l2, p * kCacheRowBytes + d_bytes);
                }
                __builtin_amdgcn_sched_barrier(0);
                lds_w[1u * 512u + lane] = Four{hv[4] | (hv[5] << 16), hv[6] | (hv[7] << 16)};
                lds_w[2u * 512u + lane] = Four{hv[8] | (hv[9] << 16), hv[10] | (hv[11] << 16)};
                lds_w[3u * 512u + lane] = Four{hv[12] | (hv[13] << 16), hv[14] | (hv[15] << 16)};
                __builtin_amdgcn_sched_barrier(0);
                lds_w[4u * 512u + lane] = Four{hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16)};
            }
            __syncthreads();

            if (do_b) {
                float r[16];
                UN for (uint32_t i = 0; i < 16u; ++i) r[i] = 0.f;
                // Rolled 2-d burst loop + double-buffered f0/f1 LDS reads (<= 40 VGPR, 0 spill!).
#pragma nounroll
                for (uint32_t d2 = 0; d2 < 8u; d2 += 2u) {
                    const uint32_t l4 = nohoist(lane) << 2;
                    const uint32_t so0 = d2 * 256u, so1 = (d2 + 1u) * 256u;
                    const float a0 = bld_f32(q_srd, l4, so0), b0 = bld_f32(q_srd, l4, 2048u + so0), c0 = bld_f32(q_srd, l4, 4096u + so0);
                    const float a1 = bld_f32(q_srd, l4, so1), b1 = bld_f32(q_srd, l4, 2048u + so1), c1 = bld_f32(q_srd, l4, 4096u + so1);
                    __builtin_amdgcn_sched_barrier(0);
                    const float q0 = a0 + b0 + c0, q1 = a1 + b1 + c1;
                    __builtin_amdgcn_sched_barrier(0);
                    UN for (uint32_t sub_d = 0; sub_d < 2u; ++sub_d) {
                        const uint32_t off = (d2 + sub_d) * 64u + lane;
                        const float q = sub_d == 0u ? q0 : q1;
                        Four f0 = lds[0u * 512u + off], f1 = lds[4u * 512u + off];
                        __builtin_amdgcn_sched_barrier(0);
                        f0 = splice_f0(f0, f1, mx, my);
                        f1 = lds[1u * 512u + off];
                        __builtin_amdgcn_sched_barrier(0);
                        fma4(q, f0, r[0], r[1], r[2], r[3]);
                        f0 = lds[2u * 512u + off];
                        fma4(q, f1, r[4], r[5], r[6], r[7]);
                        f1 = lds[3u * 512u + off];
                        fma4(q, f0, r[8], r[9], r[10], r[11]);
                        fma4(q, f1, r[12], r[13], r[14], r[15]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                // d = 8 RoPE: q8 + hv[8] issued in parallel (2 bursts of 8 via SRD -> <= 40 VGPR, 0 spill!).
                {
                    const SRD c_srd = make_srd(rm_k.a.cache);
                    const float q8 = bld_f32(q_srd, nohoist(lane) << 2, 6144u);
                    const uint32_t l2 = nohoist(lane) << 1;
                    uint32_t hv[8];
                    UN for (uint32_t j = 0; j < 8u; ++j) {
                        const uint32_t tj = j < md_b ? (16u + j) : j;
                        const uint32_t pj = q8s::uniform((first0 + base_t + tj <= pos_last ? first0 + base_t + tj : first0) % kWindowRing);
                        hv[j] = bld_u16(c_srd, l2, pj * kCacheRowBytes + 512u * 2u);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    UN for (uint32_t j = 0; j < 8u; ++j) r[j] = fmaf(q8, h2f(hv[j]), r[j]);
                    __builtin_amdgcn_sched_barrier(0);
                    UN for (uint32_t j = 0; j < 8u; ++j) {
                        const uint32_t sj = 8u + j;
                        const uint32_t pj = q8s::uniform((first0 + base_t + sj <= pos_last ? first0 + base_t + sj : first0) % kWindowRing);
                        hv[j] = bld_u16(c_srd, l2, pj * kCacheRowBytes + 512u * 2u);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    UN for (uint32_t j = 0; j < 8u; ++j) r[8u + j] = fmaf(q8, h2f(hv[j]), r[8u + j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                float x = gather16(r, lane) * 0.0625f;
                const uint32_t ll = nohoist(lane);
                if (md_b != 0u) x = bpermute_f32((ll & ~15u) | ((ll + md_b) & 15u), x);
                x = base_t + (ll & 15u) < my_n ? x : -__builtin_inff();
                const float m_old = u2f_s(mu), z_old = u2f_s(zu);
                const float top = wmax(x), mn = lane_of(fmaxf(m_old, top), 0u);
                const float e = simd::expf1(x - mn);
                float zn = e + flip<8>(e); zn += flip<4>(zn); zn += flip<2>(zn); zn += flip<1>(zn);
                const float keep = lane_of(simd::expf1(m_old - mn), 0u);
                zu = f2u_s(lane_of(z_old * keep + zn, 0u));
                mu = f2u_s(mn);
                float w16[16];
                UN for (uint32_t i = 0; i < 16u; ++i) w16[i] = lane_of(e, i);
                __builtin_amdgcn_sched_barrier(0);
                UN for (uint32_t d = 0; d < 8u; ++d) {
                    s[d] = win_val_1d<K, 512u>(lds, d * 64u + lane, md_b, w16, s[d] * keep);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        core_finish_512<K>(rm_k, c, row, row_idx, h_in, h, mrows_b, lane, has_row, mine, s, u2f_s(mu), u2f_s(zu), lds);
    }
}

// Adaptive zero-spillover CU dispatch (returns (role << 30) | arg; 0=store, 1=gate, 2=core):
//   - tot < 180 && sub == 1 && tot >= 60 && nsg <= 60 (short core, gate dominates):
//       zero-gate-first ([0..ns-1]=STORE, [ns..gs-1]=CORE, [gs..59]=GATE, [60..tot-1]=CORE) -> gate CUs stay at <= 1 core!
//   - tot < 180 (heavy core, sub >= 2, or tot < 60):
//       CORE -> GATE -> STORE (avoids stacking 3 heavy core groups on one CU!).
//   - tot == 180 (persistent loop):
//       STORE -> GATE -> CORE with balanced rmc_core_rank (2 extra rows on zero-gate CUs before 1 extra on gate CUs).
__device__ __forceinline__ uint32_t rmc_win4_rank(uint32_t g, uint32_t tot, uint32_t ng, uint32_t sub, uint32_t gate_tiles) {
    if (tot < 180u) return g - ng;
    const uint32_t cu = g % 60u, slot = g / 60u;
    if (sub >= 2u) {
        const uint32_t sg = 120u - gate_tiles;
        return cu < sg ? ((slot - 1u) * sg + cu) : ((slot == 1u ? 2u * sg : 60u + sg) + (cu - sg));
    }
    const uint32_t free_cus = 60u - ng;
    if (cu >= ng) return slot < 2u ? (slot * free_cus + (cu - ng)) : (2u * free_cus + ng + (cu - ng));
    return slot == 1u ? (2u * free_cus + cu) : (3u * free_cus + ng + cu);
}

__device__ __forceinline__ uint32_t rmc_dispatch_id(uint32_t g, uint32_t tot, uint32_t ns, uint32_t ng, uint32_t sub) {
    const uint32_t nsg = ns + ng, nc = tot - nsg;
    if (tot < 180u) {
        if (sub == 1u && nc <= 84u && tot >= 60u && nsg <= 60u) {
            const uint32_t gs = 60u - ng, f0 = gs - ns;
            if (g < ns) return g;
            if (g >= gs && g < 60u) return (1u << 30) | (g - gs);
            return (2u << 30) | (g < gs ? (g - ns) : (f0 + (g - 60u)));
        }
        if (g < nc) return (2u << 30) | g;
        if (g < nc + ng) return (1u << 30) | (g - nc);
        return g - nc - ng;
    }
    if (g < ns) return g;
    if (g < nsg) return (1u << 30) | (g - ns);
    if (nsg >= 60u) return (2u << 30) | (g - nsg);
    const uint32_t cu = g % 60u, slot = g / 60u, free_cus = 60u - nsg;
    uint32_t rank;
    if (cu >= nsg) rank = slot < 2u ? (slot * free_cus + (cu - nsg)) : (2u * free_cus + nsg + (cu - nsg));
    else rank = slot == 1u ? (2u * free_cus + cu) : (3u * free_cus + nsg + cu);
    return (2u << 30) | rank;
}

static_assert(4u * kKvRow * sizeof(Four) == 18432u && 5u * 512u * sizeof(Four) == 20480u);
}  // namespace

#define RMC_K(K) \
    extern "C" __global__ __launch_bounds__(512, 3) __attribute__((amdgpu_num_vgpr(40))) void vj_hy41_rmc_sp_k##K(RmCoreKA args) { \
        RMC_ARGS(RmCoreKA, args); __shared__ Four lds[4u * kKvRow]; \
        const uint32_t g = q8s::uniform(blockIdx.x), tot = q8s::uniform(gridDim.x); \
        const uint32_t ns = rm_k.a.store ? K : 0u, ng = rmc_gate_groups(rm_k.a.gate_tiles, K, true, rm_k.a.sub), nc = tot - ns - ng; \
        const uint32_t d = q8s::uniform(rmc_dispatch_id(g, tot, ns, ng, rm_k.a.sub)), role = d >> 30, arg = d & 0x3fffffffu; \
        if (role == 0u) { BesideKA a = rm_k.a; rm_plan(a, a.pos + arg); rm_role(a, rm_k, arg, 1u); store_role_512(a, reinterpret_cast<float*>(lds), RmcClose{uint64_t(rm_k.pool_rope) * 64u, rm_k.closed, arg, K}); } \
        else if (role == 1u) gate_role_512<K, true>(rm_k, arg, reinterpret_cast<float*>(lds)); \
        else core_sparse_512<K>(rm_k, arg, nc, lds); } \
    extern "C" __global__ __launch_bounds__(512, 3) __attribute__((amdgpu_num_vgpr(40))) void vj_hy41_rmc_win_k##K(RmCoreKA args) { \
        RMC_ARGS(RmCoreKA, args); __shared__ Four lds[5u * 512u]; \
        const uint32_t g = q8s::uniform(blockIdx.x), tot = q8s::uniform(gridDim.x); \
        const uint32_t ng = rmc_gate_groups(rm_k.a.gate_tiles, K, false, rm_k.a.sub), nc = tot - ng; \
        if constexpr (K == 4u) { \
            if (g < ng) gate_role_512<K, false>(rm_k, g, reinterpret_cast<float*>(lds)); \
            else core_window_512<K>(rm_k, q8s::uniform(rmc_win4_rank(g, tot, ng, rm_k.a.sub, rm_k.a.gate_tiles)), nc, lds); \
        } else { \
            const uint32_t d = q8s::uniform(rmc_dispatch_id(g, tot, 0u, ng, rm_k.a.sub)), role = d >> 30, arg = d & 0x3fffffffu; \
            if (role == 1u) gate_role_512<K, false>(rm_k, arg, reinterpret_cast<float*>(lds)); \
            else core_window_512<K>(rm_k, arg, nc, lds); \
        } }
#ifndef VJ_HY_RMC_BODY_ONLY
RMC_K(2)
RMC_K(3)
RMC_K(4)
#endif
