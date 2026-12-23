// SPDX-License-Identifier: AGPL-3.0-only
// Shared expert in one launch: gate/up -> SwiGLU -> Q8 -> down -> combine with the six routed planes.
//   VJ_SM_M == 1 : raw step. Replaces vj_ds41_fitq_shared_gu + vj_ds41_fitq_combine_pair (push, wait, reduce and hc_post included).
//   VJ_SM_M  > 1 : verify, 2..VJ_SM_M tokens. Replaces vj_ds41_fitq_w4_gu_act + vj_ds41_fitq_w4_combine (reads w4_pack output).
// 59 workgroups x 1024 threads, one per CU. Gate/up rows are spread over all of them; one counter in card memory
// (monotonic, one add per workgroup and launch) replaces the packet barrier. The down weights and the routed planes
// are requested before that wait. The routed down launch must be complete before this one starts.
// k7_moe.hip carries its own copy of these structs: park the header's twins in another namespace.
#define vjds41spec vjds41spec_header
#include "vj_ds41_spec_abi.hpp"
#undef vjds41spec
namespace vjds41spec { using vjds41spec_header::HcBoundaryArgs; using vjds41spec_header::RouterLogitsArgs; }
#define VJ_DS41_K7_NO_ENTRIES
#include "vj_ds41_k7_moe.hip"
#include "vj_ds41_fitq_verify.hpp"
#include "vj_ds41_fitq_shared_mega.hpp"
#if defined(VJ_SM_AR) // verify: exchange and hc_post in the same launch (replaces vj_ds41_verify_ar_post_v5 as well)
#define VJ_AR_V5_BODY_ONLY
#include "vj_ds41_verify_ar_post_v5.hip"
constexpr bool kAr = true;
#ifdef VJ_SM_PRE // and the mHC entry of the next attention block (replaces vj_ds41_verify_moe_prep_pre6)
#define VJ_HC_HELPERS_ONLY
#define VJ_HC_COMBINED
#include "vj_ds41_verify_hc_split_m.hip"
#endif
#else
constexpr bool kAr = false;
#endif
#ifdef __HIPCC__
#ifndef VJ_SM_M
#define VJ_SM_M 1
#endif
#ifndef VJ_SM_FIRST
#define VJ_SM_FIRST 4
#endif
namespace {
using namespace vegajet::ds41k7;
using namespace vegajet::ds41k7::dev;
using namespace vjsm;
using U = uint32_t;
using V4 = U __attribute__((ext_vector_type(4)));
constexpr U W = kGroups, R = 88;
template <U T> struct alignas(16) Lds {
    union {
        U x[T * 160 * 12];
        struct { U act[T * 24 * 12]; float sed[T][6][R]; float sh[T][R]; } d;
    };
#ifdef VJ_SM_PRE
    float red[4][8], inv[4];
    U won;
#endif
    float w[6 * T];
    float post[4], comb[16];
    vjds41split::v5::Weights mix[kAr ? 4 * T : 1];
    U ok;
};
__device__ __forceinline__ void put(U* blk, U l, float v) {
    const float mx = max32(fabsf(v));
    const int q = k7_q8_round(v, k7_q8_inv(mx)), s = sum32_i32(q);
    reinterpret_cast<uint8_t*>(blk)[k7_perm_nibble(l)] = uint8_t(q);
    if (!l) { blk[8] = __float_as_uint(k7_q8_scale(mx)); blk[9] = U(s); }
}
template <bool Tight = false> __device__ __forceinline__ float mac(float acc, uint4 w, U sc, const U* blk) {
    int v;
    if constexpr (Tight) { // six tokens: read the block in three steps, 48 registers
        v = dot_q4_bias_lo(w, *reinterpret_cast<const uint4*>(blk));
        asm volatile("" ::: "memory");
        v = dot_q4_bias_hi(w, *reinterpret_cast<const uint4*>(blk + 4), v);
        asm volatile("" ::: "memory");
    } else v = dot_q4_bias(w, *reinterpret_cast<const uint4*>(blk), *reinterpret_cast<const uint4*>(blk + 4));
    const uint2 z = *reinterpret_cast<const uint2*>(blk + 8);
    return fmaf(h2f(sc) * __uint_as_float(z.x), float(v - 8 * int(z.y)), acc);
}

__device__ __forceinline__ uint4 cv4(V4 v) { return __builtin_bit_cast(uint4, v); }

struct View { uint64_t down_img, sh_down_img, idx, w, status, post, comb, gate, up, x, scratch, out; U experts, m; float limit; };
__device__ __forceinline__ View view(const Args& a) {
    return {a.d.down_img, a.d.sh_down_img, a.d.idx, a.d.w, a.d.status, a.d.post, a.d.comb, a.gate, a.up, a.x, a.scratch, a.d.ar.out, a.d.experts, a.m, a.limit};
}
__device__ __forceinline__ const vjds41split::ArArgs& ar_of(const VerifyArgs& a) { return a.ar; }
__device__ __forceinline__ const vjds41split::ArArgs& ar_of(const PreArgs& a) { return a.v.ar; }
__device__ __forceinline__ View view(const VerifyArgs& a) {
    return {a.down_img, a.sh_down, a.idx, a.w, a.ar.status, a.ar.post, a.ar.comb, a.gate, a.up, a.x, a.scratch, a.ar.partial, a.experts, a.ar.M, a.limit};
}
__device__ __forceinline__ View view(const PreArgs& a) { return view(a.v); }
#ifdef VJ_SM_PRE
using TrunkSrdP = __amdgpu_buffer_rsrc_t;
// Four consecutive columns per lane. An octet now owns an entire Q8 block;
// keep the exact scalar max, code rounding, and integer Q8_1 sum.
__device__ __forceinline__ void emit4(const PreArgs& pa, unsigned m, unsigned c, F4 raw, float iv) {
    const struct { uint64_t norm_w, y, ybf16, yq8, yq8s, yq1; } a{pa.gamma, at(pa.pre, pa.y), at(pa.pre, pa.ybf16), at(pa.pre, pa.yq8), at(pa.pre, pa.yq8s), at(pa.pre, pa.yq1)};
    unsigned offset = m * D + c;
    F4 y = raw * iv;
    if (a.norm_w) raw = y = y * load4(vjgc<float>(a.norm_w) + c);
    if (a.y) *reinterpret_cast<VJG<F4>>(vjg<float>(a.y) + offset) = y;
    if (a.ybf16) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            vjg<uint16_t>(a.ybf16)[offset + j] = vjf::f2bf(y[j]);
    }
    if (!a.yq8 && !a.yq1) return;
    float mx = fmaxf(fmaxf(fabsf(raw[0]), fabsf(raw[1])), fmaxf(fabsf(raw[2]), fabsf(raw[3])));
    mx = fmaxf(mx, xor32<4>(mx));
    mx = fmaxf(mx, xor32<2>(mx));
    mx = fmaxf(mx, xor32<1>(mx));
    unsigned q = 0;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int code = vjf::q8_code(raw[j], mx);
        sum += code;
        q |= (unsigned(code) & 255) << (8 * j);
    }
    if (a.yq8) vjg<unsigned>(a.yq8)[offset / 4] = q;
    if (a.yq1) {
        vjg<unsigned>(a.yq1)[offset / 32 * 9 + (c % 32) / 4] = q;
        sum += xor32<4>(sum);
        sum += xor32<2>(sum);
        sum += xor32<1>(sum);
    }
    if (!(c % 32)) {
        const float d0 = vjf::q8_scale(mx), d = a.norm_w ? d0 : d0 * iv;
        if (a.yq8s) vjg<float>(a.yq8s)[offset / 32] = d;
        if (a.yq1) {
            auto b = vjg<Q8_1>(a.yq1) + offset / 32;
            b->d = vjf::f2h(d);
            b->s = vjf::f2h(d * float(sum));
        }
    }
}

template <class L> __device__ __forceinline__ void pre_step(L& s, U M, U wg, U wave) {
    namespace bar = vegajet::bar0;
    auto kp = __builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(kp)); // read these arguments here, not at the kernel entry (scalar registers)
    const PreArgs& a = *reinterpret_cast<const PreArgs*>(kp);
    const U tid = threadIdx.x, g = wave >> 2, t = tid & 255;
    const uint64_t sync = a.v.scratch, hcv = a.v.ar.hc;
    const U per = W / M, n = (26 + per - 1) / per, m = wg / per, job = g * per + (wg - m * per); // 24 rows, squares, collapse
    const bool live = m < M && g < n && job < 26;
    bar::drain_own_stores();
    __syncthreads();
    if (!tid) {
        const U old = __hip_atomic_fetch_add(gptr<U>(sync) + kPreCount, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), target = (old / W + 1) * W;
        const uint64_t t0 = vegajet::vmar::ar_clock();
        bool ok = true;
        while (int(bar::load_poll_word<true>(sync + 4 * kPreCount) - target) < 0)
            if (vegajet::vmar::ar_clock() - t0 >= bar::kTimeoutTicks) { atomicOr(gptr<U>(a.v.ar.status), 2u); ok = false; break; }
        s.ok = ok && !bar::load_poll_word<true>(a.v.ar.status);
        s.won = 0;
        __threadfence(); // drop this CU's old copies of hc
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (!s.ok || m >= M) return;
    const auto row = vjg<sp::RowScratch>(a.v.ar.scratch + offsetof(sp::Scratch, row)) + m;
    const auto ld = [&](TrunkSrdP r, U o) { return __builtin_bit_cast(F4, __builtin_amdgcn_raw_buffer_load_b128(r, t * 16, o, 0)); };
    const uint64_t hb = hcv + uint64_t(m) * H * 4;
    const auto hs = make_srd(hb);
    if (live && job < 25) {
        const auto ws = make_srd(job == 24 ? hb : a.fn + uint64_t(job) * H * 4);
        F4 d{};
#pragma nounroll
        for (U i = 0; i < H; i += 4096) {
            F4 x[4], v[4];
#pragma unroll
            for (U k = 0; k < 4; ++k) { x[k] = ld(hs, (i + 1024 * k) * 4); v[k] = ld(ws, (i + 1024 * k) * 4); }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (U k = 0; k < 4; ++k)
#pragma unroll
                for (U j = 0; j < 4; ++j) d[j] = fmaf(x[k][j], v[k][j], d[j]);
        }
        float x = (d[0] + d[1]) + (d[2] + d[3]);
        x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
        if (!(t & 31)) s.red[g][t / 32] = x;
    }
    const auto col = [&](F4 p, U k) {
        const F4 x = ld(hs, k * 4096), y = ld(hs, k * 4096 + 20480), u = ld(hs, k * 4096 + 40960), w = ld(hs, k * 4096 + 61440);
        __builtin_amdgcn_sched_barrier(0);
        F4 z;
#pragma unroll
        for (U j = 0; j < 4; ++j) z[j] = vjf::hc_verify_collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], w[j]);
        return z;
    };
    F4 p{}; // the stripes are computed again after the join
    if (live && job == 25) {
        p = load4(vjgc<float>(at(a.pre, a.pre_in)) + m * 4);
        F4 q{};
#pragma nounroll
        for (U i = 0; i < 5; ++i) {
            const F4 z = col(p, i);
#pragma unroll
            for (U j = 0; j < 4; ++j) q[j] = fmaf(z[j], z[j], q[j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        float x = (q[0] + q[1]) + (q[2] + q[3]);
        x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
        if (!(t & 31)) s.red[g][t / 32] = x;
    }
    __syncthreads();
    if (live && !t) {
        const float* r = s.red[g];
        const float v = mg::ordered8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        if (job < 24) row->dot[job] = v;
        else if (job == 24) row->x2 = v;
        else s.inv[g] = 1.f / sqrtf(v / D + a.norm_eps);
    }
    __syncthreads();
    if (live && job == 25) {
#pragma nounroll
        for (U i = 0; i < 5; ++i) {
            emit4(a, m, t * 4 + i * 1024, col(p, i), s.inv[g]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    bar::drain_own_stores();
    __syncthreads();
    if (!tid) { __threadfence(); s.won = atomicInc(gptr<U>(sync) + kPreTok + m, per - 1) == per - 1; }
    __syncthreads();
    if (s.won && tid < 32) {
        __threadfence();
        sp::HcArgs h{}; h.hc_scale = at(a.fn, a.scale); h.hc_base = at(a.fn, a.base); h.pre = a.pre; h.post = at(a.pre, a.post); h.comb = at(a.pre, a.comb);
        h.hc_eps = a.hc_eps; h.norm_eps = a.norm_eps;
        sinkhorn(h, row, m, tid);
    }
}
#endif
template <U T, class A> __device__ __forceinline__ void run(const A& args) {
    const View a = view(args);
    const View& d = a;
    const U tid = threadIdx.x, wg = blockIdx.x, M = T == 1 ? 1u : a.m;
    __builtin_assume(M >= 1 && M <= T);
    __shared__ Lds<T> sm;
    const U wave = __builtin_amdgcn_readfirstlane(tid >> 6), hw = tid >> 5, l = tid & 31;

    // 1. activation to LDS, this wave's two gate or up rows, router weights: all requested before the first wait
    float xf[5];
    V4 xc0{}, xc1{}; using V2 = U __attribute__((ext_vector_type(2))); V2 xm{};
    if constexpr (T == 1) {
#pragma unroll
        for (U k = 0; k < 5; ++k) xf[k] = gptr<const float>(a.x)[tid + k * 1024];
    } else {
        const auto q = gptr<const V4>(a.x);
        if (tid < M * 320) xc0 = q[tid];
        if (tid + 1024 < M * 320) xc1 = q[tid + 1024];
        if (tid < M * 160) xm = gptr<const V2>(a.x + fitq_verify::w4_meta)[tid];
    }
    const U pair = wg + W * wave;
    const bool gu = pair < 768;
    uint4 gw[5]; U gs[5];
    U off = 0;
    constexpr U first = T == 1 ? 5 : T <= 4 ? 4 : VJ_SM_FIRST; // verify: the rest goes out once the activation registers are free
    constexpr U early = T > 4 ? 4 : 5; // six tokens: the last block follows the first dot products (registers)
    const auto gsrd = make_srd(pair >= 384 ? a.up : a.gate);
    const auto ask = [&](U k) {
        gw[k] = ld_b128<3>(gsrd, off + 16 * l + 512 * k);
        gs[k] = ld_b16<3>(gsrd, off + 2560 + 2 * l + 64 * k);
    };
    if (gu) {
        const bool up = pair >= 384;
        asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off) : "v"(2 * (pair - (up ? 384u : 0u)) + (hw & 1)), "s"(2880u));
#pragma unroll
        for (U k = 0; k < first; ++k) ask(k);
    }
    if constexpr (T == 1) {
        asm volatile("" :: "v"(xf[0]), "v"(xf[1]), "v"(xf[2]), "v"(xf[3]), "v"(xf[4]));
#pragma unroll
        for (U k = 0; k < 5; ++k) put(sm.x + (hw + 32 * k) * 12, l, xf[k]);
    } else {
#pragma unroll
        for (U k = 0; k < 2; ++k) {
            const U i = tid + k * 1024;
            if (i < M * 320) *reinterpret_cast<V4*>(sm.x + (i >> 1) * 12 + (i & 1) * 4) = k ? xc1 : xc0;
        }
        if (tid < M * 160) *reinterpret_cast<V2*>(sm.x + tid * 12 + 8) = xm;
    }
    if constexpr (first < 5) { __builtin_amdgcn_sched_barrier(0); if (gu) for (U k = first; k < early; ++k) ask(k); }
    // small loads last: the activation registers are free again
    int idv = 0; float wv = 0, pv = 0, cv = 0;
    if (tid < 6 * M) { idv = gptr<const int>(d.idx)[tid]; wv = gptr<const float>(d.w)[tid]; }
    if constexpr (T == 1) {
        if (tid < 4) pv = ld_nt_f32(gptr<const float>(d.post) + tid);
        if (tid < 16) cv = ld_nt_f32(gptr<const float>(d.comb) + tid);
    }
    if (tid < 6 * M) {
        const bool live = k7_slot_active(idv, wv);
        if (live && U(idv) >= d.experts) mark_status(d.status);
        sm.w[tid] = live && U(idv) < d.experts ? wv : 0.f;
    }
    if constexpr (T == 1) { if (tid < 4) sm.post[tid] = pv; if (tid < 16) sm.comb[tid] = cv; }
    __syncthreads();

    // 2. gate/up products
    const auto out = gptr<float>(a.scratch + kGuOff);
    if (gu) {
        float acc[T];
#pragma unroll
        for (U m = 0; m < T; ++m) acc[m] = 0.f;
#pragma unroll
        for (U k = 0; k < 5; ++k) {
            if (early < 5 && k == 1) ask(4);
#pragma unroll
            for (U m = 0; m < T; ++m)
                if (m < M) { acc[m] = mac<(T > 4)>(acc[m], gw[k], gs[k], sm.x + (m * 160 + k * 32 + l) * 12);
                             if constexpr (T > 1) { asm volatile("" : "+v"(acc[m])); __builtin_amdgcn_sched_barrier(0); } }
        }
#pragma unroll
        for (U m = 0; m < T; ++m) if (m < M) {
            const float y = sum32(acc[m]);
            if (!l) __builtin_nontemporal_store(y, out + m * 1536 + 2 * pair + (hw & 1));
        }
    }
    vegajet::bar0::drain_own_stores();
    __syncthreads();

    // 3. count in; request down weights and routed planes; wait for the other workgroups
    const bool lead = tid == 1023;
    U target = 0;
    if (lead) {
        const U old = __hip_atomic_fetch_add(gptr<U>(a.scratch), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        target = (old / W + 1) * W;
    }
    const U r0 = wg * R, rows = r0 + R <= 5120 ? R : 5120 - r0;
    const U row = tid >> 3, kl = tid & 7;
    const bool dn = tid < R * 8 && row < rows;
    V4 w0, w1, w2; U s0 = 0, s1 = 0, s2 = 0;
    if (wave < R / 8) {
        const auto rs = make_srd(d.sh_down_img);
        if (dn) {
            U o;
            asm("v_mul_u32_u24 %0, %1, %2" : "=v"(o) : "v"(r0 + row), "s"(432u));
            w0 = __builtin_bit_cast(V4, ld_b128<3>(rs, o + 16 * kl)); w1 = __builtin_bit_cast(V4, ld_b128<3>(rs, o + 16 * kl + 128)); w2 = __builtin_bit_cast(V4, ld_b128<3>(rs, o + 16 * kl + 256));
            s0 = ld_b16<3>(rs, o + 384 + 2 * kl); s1 = ld_b16<3>(rs, o + 400 + 2 * kl); s2 = ld_b16<3>(rs, o + 416 + 2 * kl);
            asm volatile("" :: "v"(w0), "v"(w1), "v"(w2), "v"(s0), "v"(s1), "v"(s2));
        }
    } else {
        // 320 lanes, four rows of one plane each
#pragma nounroll
        for (U p = tid - R * 8; p < M * 6 * (R / 4); p += 1024 - R * 8) {
            const U s = p / (R / 4), c = (p % (R / 4)) * 4;
            if (c >= rows) continue;
            const float4 v = gptr<const float4>(d.down_img)[s * 1280 + (r0 + c) / 4];
            const float rw = sm.w[s];
            float* o = &sm.d.sed[0][0][0] + s * R + c;
            o[0] = rw ? v.x * rw : 0.f; o[1] = rw ? v.y * rw : 0.f; o[2] = rw ? v.z * rw : 0.f; o[3] = rw ? v.w * rw : 0.f;
        }
    }
    if (lead) {
        const uint64_t t0 = vegajet::vmar::ar_clock();
        bool ok = true;
        while (int(vegajet::bar0::load_poll_word<true>(a.scratch) - target) < 0)
            if (vegajet::vmar::ar_clock() - t0 >= vegajet::bar0::kTimeoutTicks) { ok = false; break; }
        if (!ok && d.status) atomicOr(gptr<U>(d.status), 2u);
        if constexpr (kAr) ok = ok && !__builtin_nontemporal_load(gptr<const U>(a.status)); // same veto as ar_post
        sm.ok = ok;
    }
    __syncthreads();
    if (!sm.ok) return;

    // 4. SwiGLU and Q8 of the whole hidden vector, in every workgroup
    {
        constexpr U N = (T * 24 + 31) / 32;
        float g[N], u[N];
#pragma unroll
        for (U k = 0; k < N; ++k) {
            const U b = hw + 32 * k;
            if (b < M * 24) {
                const U m = b / 24, i = m * 1536 + (b - m * 24) * 32 + l;
                g[k] = __builtin_nontemporal_load(gptr<const float>(a.scratch + kGuOff) + i);
                u[k] = __builtin_nontemporal_load(gptr<const float>(a.scratch + kGuOff) + i + 768);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U k = 0; k < N; ++k) {
            const U b = hw + 32 * k;
            if (b < M * 24) put(sm.d.act + b * 12, l, k7_swiglu(g[k], u[k], a.limit));
        }
    }
    __syncthreads();

    // 5. shared down
    if (dn) {
#pragma nounroll
        for (U m = 0; m < M; ++m) {
            const U* q = sm.d.act + (m * 24 + kl) * 12;
            const float acc = mac(mac(mac(0.f, cv4(w0), s0, q), cv4(w1), s1, q + 96), cv4(w2), s2, q + 192);
            const float y = sum8(acc);
            if (!kl) sm.d.sh[m][row] = y;
        }
    }
    if constexpr (kAr) if (tid >= R * 8 && tid < R * 8 + 4 * M)
        sm.mix[tid - R * 8] = vjds41split::v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), tid - R * 8);
    __syncthreads();

    // 6. combine
    if constexpr (kAr) {
        namespace v5 = vjds41split::v5;
        const auto& ar = ar_of(args);
        const uint32_t tile = wg;
        // push: eight columns of one token per lane
        const U pm = tid / (R / 8), pc = (tid % (R / 8)) * 8;
        bool good = true;
        if (pm < M && pc < rows) {
            const auto& s = sm.d.sed[pm]; const auto& h = sm.d.sh[pm];
            U pay[4];
#pragma unroll
            for (U i = 0; i < 4; ++i) {
                const U r = pc + 2 * i;
                const float lo = k7_combine7(s[0][r], s[1][r], s[2][r], s[3][r], s[4][r], s[5][r], h[r]);
                const float hi = k7_combine7(s[0][r+1], s[1][r+1], s[2][r+1], s[3][r+1], s[4][r+1], s[5][r+1], h[r+1]);
                good = good && vegajet::vmar::ar_finite_half(lo) && vegajet::vmar::ar_finite_half(hi);
                pay[i] = v5::pair(lo, hi);
            }
            const U index = v5::wire(M, ar.epoch, ar.me, pm * 5120 + r0 + pc) / 8;
            const V4 v{pay[0], pay[1], pay[2], pay[3]};
#pragma unroll
            for (U c = 0; c < 3; ++c) __builtin_nontemporal_store(v, gptr<V4>(ar.peer_rx[c]) + index);
        }
        if (!v5_publish_wait<true, 2>(ar, tile, tid, &sm.ok, good)) return;
        const U q = tid % (R / 4), m = tid / (R / 4);
        if (m < M && q * 4 < rows) {
            using namespace v5;
            const U elem = m * 5120 + r0 + 4 * q, pitch = M * 1280;
            const auto rx = vjgc<U2>(ar.rx) + wire(M, ar.epoch, 0, elem) / 4;
            const U2 x = load_nt(rx), y = load_nt(rx + pitch), z = load_nt(rx + 2 * pitch);
            auto hc = vjg<F4>(ar.hc) + (elem + 3 * m * 5120) / 4;
            const F4 q0 = hc[0], q1 = hc[1280], q2 = hc[2560], q3 = hc[3840];
            __builtin_amdgcn_sched_barrier(0);
            const F4 f = reduce_t<true>(x, y, z);
            vjg<F4>(ar.out)[elem / 4] = f;
#pragma nounroll
            for (U k = 0; k < 4; ++k) hc[k * 1280] = update_t<true>(sm.mix[4 * m + k], f, q0, q1, q2, q3);
        }
#ifdef VJ_SM_PRE
        pre_step(sm, M, wg, wave);
#endif
    } else if constexpr (T > 1) {
        bool bad = false;
        const U m = tid / R, r = tid % R;
        if (m < M && r < rows) {
            const auto& s = sm.d.sed[m];
            const float y = k7_combine7(s[0][r], s[1][r], s[2][r], s[3][r], s[4][r], s[5][r], sm.d.sh[m][r]);
            bad = !vegajet::vmar::ar_finite_half(y);
            gptr<float>(d.out)[m * 5120 + r0 + r] = y;
        }
        if (bad && d.status) atomicOr(gptr<U>(d.status), 2u);
    } else {
        const auto& ar = args.d.ar;
        bool bad = false;
        if (tid < rows / 2) {
            const auto& s = sm.d.sed[0];
            const U r = tid * 2;
            const float y0 = k7_combine7(s[0][r], s[1][r], s[2][r], s[3][r], s[4][r], s[5][r], sm.d.sh[0][r]);
            const float y1 = k7_combine7(s[0][r+1], s[1][r+1], s[2][r+1], s[3][r+1], s[4][r+1], s[5][r+1], sm.d.sh[0][r+1]);
            bad = !vegajet::bar0::push_pair_3(ar, r0 + r, y0, y1);
        }
        const bool reject = __any(bad);
        if (!vegajet::bar0::publish_and_wait<false>(ar, wg, tid, reinterpret_cast<U*>(d.status), reject)) return;
        const U pr = ar_row_stride(ar) >> 1, p = r0 / 2 + tid;
        if (tid < rows / 2) {
            const auto rx = gptr<const U>(ar.rx) + uint64_t(ar.epoch & 1u) * ar.n * pr + p;
            const auto h = gptr<float>(args.d.hc) + 2 * p;
            const U w0 = __builtin_nontemporal_load(rx), w1 = __builtin_nontemporal_load(rx + pr), w2 = __builtin_nontemporal_load(rx + 2 * pr);
            using F2 = float __attribute__((ext_vector_type(2)));
            F2 q[4];
#pragma unroll
            for (U j = 0; j < 4; ++j) q[j] = __builtin_nontemporal_load(reinterpret_cast<GPtr<const F2>>(h + j * 5120));
            __builtin_amdgcn_sched_barrier(0);
            const F2 f{k7_wire_reduce3(w0, w1, w2, 0), k7_wire_reduce3(w0, w1, w2, 1)};
            *reinterpret_cast<GPtr<F2>>(gptr<float>(ar.out) + 2 * p) = f;
#pragma unroll
            for (U k = 0; k < 4; ++k) {
                const float pk = sm.post[k], c0 = sm.comb[k], c1 = sm.comb[4 + k], c2 = sm.comb[8 + k], c3 = sm.comb[12 + k];
                *reinterpret_cast<GPtr<F2>>(h + k * 5120) = F2{k7_hc_post_elem(f[0], q[0][0], q[1][0], q[2][0], q[3][0], pk, c0, c1, c2, c3),
                                                               k7_hc_post_elem(f[1], q[0][1], q[1][1], q[2][1], q[3][1], pk, c0, c1, c2, c3)};
            }
        }
    }
}
} // namespace
#ifdef VJ_SM_PRE
#define SM_N_(M) vj_ds41_fitq_shared_pre_m##M
#define SM_ARGS vjsm::PreArgs
#define SM_AR ar_of(a)
#define SM_V a.v
#else
#define SM_N_(M) vj_ds41_fitq_shared_mega_m##M
#define SM_ARGS vjsm::VerifyArgs
#define SM_V a
#endif
#define SM_N(M) SM_N_(M)
#if VJ_SM_M == 1
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48))) void SM_N(VJ_SM_M)(const vjsm::Args a) {
    const auto& d = a.d;
    // Uniform (kernarg only): every workgroup leaves before the counter or none does.
    if (gridDim.x != vjsm::kGroups || blockDim.x != 1024 || d.inter != 768 || !(a.limit > 0.f) || !a.scratch || !a.x || a.m != 1 ||
        d.ar.rows != 5120 || d.ar.tile_rows != 88 || !d.hc || !d.post || !d.comb) {
        if (!threadIdx.x) mark_status(d.status);
    } else run<1>(a);
    vegajet::bar0::drain_own_stores();
}
#else
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48))) void SM_N(VJ_SM_M)(const SM_ARGS a) {
    if (gridDim.x != vjsm::kGroups || blockDim.x != 1024 || !(SM_V.limit > 0.f) || !SM_V.scratch || !SM_V.x || SM_V.ar.M < 2 || SM_V.ar.M > VJ_SM_M ||
        (kAr && (!SM_V.ar.hc || !SM_V.ar.write_out || !SM_V.ar.epoch))) {
        if (!threadIdx.x) mark_status(SM_V.ar.status);
    } else run<VJ_SM_M>(a);
    vegajet::bar0::drain_own_stores();
}
#endif
#endif
