// Hy4.1 batched prefill: router, grouping of tokens by expert, gather and combine around the expert products (vj_hy41_prefill_expert.hip).
// Everything is a function of the batch alone (bitmaps and prefix sums, no arrival order), so a run repeats bit for bit.
//   router:  logits f32[N][512]            -> ids u32[N][16], w f32[N][16], bitmap u32[512][N/32] (OR, zero before)
//   plan:    bitmap, ids                   -> tasks per class c (T = 16, 8, 4, 2, 1): expert[c][.], token[c][.][T], count[c]; map u32[N][16]; bitmap back to zero
//   gather:  u f32[N][1536], token[c]      -> x[c] f32[task][1536][T], empty slots 0
//   combine: d[c] f32[task][T][1536], map  -> f32[N/32][1536][32]
#include "vj_hy41_prefill_common.hiph"
#define VJ_WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))
#define VJ_FI __device__ __forceinline__
#ifdef VJ_EMU
#define VJ_G(T, p) ((T*)(p))
#else
#define VJ_G(T, p) ((__attribute__((address_space(1))) T*)(p))
#endif
constexpr uint32_t kPreE = 512, kPreK = 16, kPreC = 5, kPreNone = 0xffffffffu;
VJ_FI uint32_t vj_class_t(uint32_t c) { return 16u >> c; }
struct VjHy41MoeArgs {
    uint64_t logits, bias, ids, w, bitmap, count, map;
    uint64_t expert[5], token[5], x[5], d[5];     // class c: capacity cap[c] tasks
    uint64_t u, out;
    uint32_t cap[5], N;
    float scale; uint32_t cls;                    // cls: class of a gather launch
};
VJ_FI uint32_t vj_map(uint32_t c, uint32_t task, uint32_t slot) { return c << 28 | task << 4 | slot; }

// ---------------- router: grid x = N, 64 threads, one wave per token, 8 experts per lane; rank = number of better experts
struct VjRoute { float p[8], key[8]; };
VJ_FI void vj_route_keys(const VjHy41MoeArgs& a, uint32_t t, uint32_t lane, float* lds, VjRoute& r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t e = lane * 8 + i; const float l = vj_ld<float>(a.logits + ((uint64_t)t * kPreE + e) * 4); r.p[i] = 1.f / (1.f + expf(-l)); const float key = r.p[i] + vj_ld<float>(a.bias + (uint64_t)e * 4);
        // A NaN must not give multiple experts rank zero and leave slots uninitialized.
        // Keep invalid data visible in weights, but give the sort a total order.
        if (__builtin_isnan(key)) r.p[i] = key;
        lds[e] = r.key[i] = __builtin_isnan(key) ? __builtin_inff() : key;
#ifndef VJ_EMU
        // Materialize the probability now, not a lane mask live across rank().
        asm volatile("" : "+v"(r.p[i]));
#endif
    }
}
VJ_FI void vj_route_rank(const VjHy41MoeArgs& a, uint32_t t, uint32_t lane, const float* lds, const VjRoute& r, float* top) {
    uint32_t n[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) n[i] = 0;
#pragma nounroll
    for (uint32_t j = 0; j < kPreE; j += 2) {
        const float2 k = *(const float2*)(lds + j);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const uint32_t e = lane * 8 + i; const float m = r.key[i];
            n[i] += (k.x > m) | ((k.x == m) & (j < e)); n[i] += (k.y > m) | ((k.y == m) & (j + 1 < e));
#ifndef VJ_EMU
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) if (n[i] < kPreK) {
        const uint32_t e = lane * 8 + i; vj_st<uint32_t>(a.ids + ((uint64_t)t * kPreK + n[i]) * 4, e); top[n[i]] = r.p[i];
        __hip_atomic_fetch_or(VJ_G(uint32_t, a.bitmap) + e * (a.N / 32) + t / 32, 1u << (t & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}
VJ_FI void vj_route_weight(const VjHy41MoeArgs& a, uint32_t t, uint32_t lane, const float* top) {
    if (lane >= kPreK) return;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += top[j];
    vj_st<float>(a.w + ((uint64_t)t * kPreK + lane) * 4, top[lane] / fmaxf(s, 6.103515625e-5f) * a.scale);
}
// ---------------- plan: one group of 512 threads, thread = expert
struct VjPlan { uint32_t n, c[5]; };              // tokens of the expert, its tasks per class
VJ_FI void vj_plan_count(const VjHy41MoeArgs& a, uint32_t e, VjPlan& p) {
    p.n = 0; const uint32_t W = a.N / 32; const uint64_t b = a.bitmap + (uint64_t)e * W * 4;
    for (uint32_t i = 0; i < W; ++i) p.n += __builtin_popcount(vj_ld<uint32_t>(b + (uint64_t)i * 4));
    const uint32_t r = p.n & 15u;
    p.c[0] = p.n / 16 + (r > 8); p.c[1] = r > 4 && r <= 8; p.c[2] = r > 2 && r <= 4; p.c[3] = r == 2; p.c[4] = r == 1;
}
// first[c]: number of tasks of class c that belong to lower experts
VJ_FI void vj_plan_write(const VjHy41MoeArgs& a, uint32_t e, const VjPlan& p, const uint32_t* first) {
    const uint32_t W = a.N / 32; const uint64_t b = a.bitmap + (uint64_t)e * W * 4;
    for (uint32_t c = 0; c < kPreC; ++c) for (uint32_t i = 0; i < p.c[c]; ++i) if (first[c] + i < a.cap[c]) vj_st<uint32_t>(a.expert[c] + (uint64_t)(first[c] + i) * 4, e);
    uint32_t k = 0; const uint32_t full = p.n & ~15u, rc = p.c[1] ? 1u : p.c[2] ? 2u : p.c[3] ? 3u : p.c[4] ? 4u : 0u;
    for (uint32_t i = 0; i < W; ++i) {
        uint32_t m = vj_ld<uint32_t>(b + (uint64_t)i * 4);
        while (m) {
            const uint32_t t = i * 32 + __builtin_ctz(m); m &= m - 1;
            const uint32_t c = k < full ? 0u : rc, s = k & 15u, task = first[c] + (c ? 0u : k >> 4);
            if (task < a.cap[c]) {
                vj_st<uint32_t>(a.token[c] + ((uint64_t)task * vj_class_t(c) + s) * 4, t);
                const uint64_t id = a.ids + (uint64_t)t * kPreK * 4; uint32_t j = 0;
#pragma unroll
                for (int q = 0; q < 16; ++q) if (vj_ld<uint32_t>(id + (uint64_t)q * 4) == e) j = q;
                vj_st<uint32_t>(a.map + ((uint64_t)t * kPreK + j) * 4, vj_map(c, task, s));
            }
            ++k;
        }
        vj_st<uint32_t>(b + (uint64_t)i * 4, 0u);
    }
    if (p.n) { const uint32_t c = rc, T = vj_class_t(c), task = first[c] + (c ? 0u : p.c[0] - 1u); if (task < a.cap[c]) for (uint32_t s = c || (p.n & 15u) ? p.n & 15u : 16u; s < T; ++s) vj_st<uint32_t>(a.token[c] + ((uint64_t)task * T + s) * 4, kPreNone); }
}
// ---------------- gather: grid x = cap[cls] * 6, 256 threads; thread = column
template <int T> VJ_FI void vj_gather(const VjHy41MoeArgs& a) {
    const uint32_t c = a.cls, task = blockIdx.x / 6, k = (blockIdx.x % 6) * 256 + threadIdx.x;
    if (task >= vj_ld<uint32_t>(a.count + (uint64_t)c * 4)) return;
    const uint64_t tok = a.token[c] + (uint64_t)task * T * 4; float v[T];
#pragma unroll
    for (int s = 0; s < T; ++s) { const uint32_t t = vj_ld<uint32_t>(tok + (uint64_t)s * 4); v[s] = t == kPreNone ? 0.f : vj_ld<float>(a.u + ((uint64_t)t * 1536 + k) * 4); }
    const uint64_t x = a.x[c] + ((uint64_t)task * 1536 + k) * T * 4;
    if constexpr (T >= 4) {
#pragma unroll
        for (int s = 0; s < T; s += 4) vj_st<VjF4>(x + (uint64_t)s * 4, VjF4{v[s], v[s + 1], v[s + 2], v[s + 3]});
    } else
#pragma unroll
        for (int s = 0; s < T; ++s) vj_st<float>(x + (uint64_t)s * 4, v[s]);
}
// ---------------- combine: grid x = 6, y = N / 32, 256 threads; thread = row. Order of the sum = router order
VJ_FI void vj_combine(const VjHy41MoeArgs& a) {
    const uint32_t r = blockIdx.x * 256 + threadIdx.x, g = blockIdx.y;
#pragma nounroll
    for (uint32_t i = 0; i < 32; i += 4) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma nounroll
        for (uint32_t j = 0; j < kPreK; ++j) {
            float v[4], w[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t t = g * 32 + i + q, m = vj_ld<uint32_t>(a.map + ((uint64_t)t * kPreK + j) * 4), c = m >> 28; w[q] = vj_ld<float>(a.w + ((uint64_t)t * kPreK + j) * 4);
                v[q] = vj_ld<float>(a.d[c] + (((uint64_t)((m >> 4) & 0xffffffu) * vj_class_t(c) + (m & 15u)) * 1536 + r) * 4);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) s[q] += w[q] * v[q];
        }
        vj_st<VjF4>(a.out + (((uint64_t)g * 1536 + r) * 32 + i) * 4, VjF4{s[0], s[1], s[2], s[3]});
    }
}
// ---------------- y = silu(g) * v, with clamp: silu(min(g, clamp)) * clamp(v). grid x = n / 1024 (n floats, a multiple of 1024), 256 threads
struct VjHy41ActArgs { uint64_t g, v, y, count; float clamp; uint32_t per; };   // count: u32*, number of tasks of per floats each, 0 = all
VJ_FI void vj_act(const VjHy41ActArgs& a) {
    const uint64_t i = ((uint64_t)blockIdx.x * 256 + threadIdx.x) * 4; if (a.count && i >= (uint64_t)vj_ld<uint32_t>(a.count) * a.per) return;  // odd T1 task count: half of last group is inactive
#pragma unroll
    for (int k = 0; k < 4; ++k) { float g = vj_ld<float>(a.g + (i + k) * 4), v = vj_ld<float>(a.v + (i + k) * 4); if (a.clamp > 0.f) { g = fminf(g, a.clamp); v = fminf(fmaxf(v, -a.clamp), a.clamp); } vj_st<float>(a.y + (i + k) * 4, g / (1.f + expf(-g)) * v); }
}
#if !defined(VJ_EMU) && !defined(VJ_MOE_LIB)
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_act(VjHy41ActArgs a) { vj_act(a); }
extern "C" __global__ VJ_WG(64) void vj_hy41_pre_router(VjHy41MoeArgs a) {   // grid x = N
    __shared__ __align__(16) float key[kPreE]; __shared__ float top[kPreK]; VjRoute r; const uint32_t t = blockIdx.x, l = threadIdx.x;
    vj_route_keys(a, t, l, key, r); __syncthreads(); vj_route_rank(a, t, l, key, r, top); __syncthreads(); vj_route_weight(a, t, l, top);
}
extern "C" __global__ VJ_WG(512) void vj_hy41_pre_plan(VjHy41MoeArgs a) {   // grid x = 1
    __shared__ uint32_t s[2][kPreE][kPreC]; const uint32_t e = threadIdx.x; VjPlan p; vj_plan_count(a, e, p);
#pragma unroll
    for (int c = 0; c < 5; ++c) s[0][e][c] = p.c[c];
    __syncthreads(); uint32_t cur = 0;
    for (uint32_t h = 1; h < kPreE; h *= 2, cur ^= 1) {                     // inclusive prefix sums
#pragma unroll
        for (int c = 0; c < 5; ++c) s[cur ^ 1][e][c] = s[cur][e][c] + (e >= h ? s[cur][e - h][c] : 0u);
        __syncthreads();
    }
    uint32_t first[5];
#pragma unroll
    for (int c = 0; c < 5; ++c) { first[c] = s[cur][e][c] - p.c[c]; if (e == kPreE - 1) vj_st<uint32_t>(a.count + (uint64_t)c * 4, s[cur][e][c]); }   // above cap: the host stops the run
    vj_plan_write(a, e, p, first);
}
#define VJ_GA(T) extern "C" __global__ VJ_WG(256) void vj_hy41_pre_gather_t##T(VjHy41MoeArgs a) { vj_gather<T>(a); }
VJ_GA(16) VJ_GA(8) VJ_GA(4) VJ_GA(2) VJ_GA(1)
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_combine(VjHy41MoeArgs a) { vj_combine(a); }
#endif

// ================ FFN v7: high-occupancy MoE plumbing (exact FP32, bit-identical router & combine, 4 classes T={8,4,2,1}) ================
VJ_FI uint32_t vj_c4_t(uint32_t c) { return 8u >> c; }
struct VjHy41ActAllArgs {
    uint64_t d[4], a[4], count;
    uint32_t cap[4];
    float clamp; uint32_t stride;
};

#ifdef VJ_EMU
VJ_FI void vj_router_v2_cpu(const VjHy41MoeArgs& a, uint32_t t) {
    float p[kPreE], key[kPreE];
    bool alive[kPreE];
    for (uint32_t e = 0; e < kPreE; ++e) {
        const float l = vj_ld<float>(a.logits + ((uint64_t)t * kPreE + e) * 4u);
        p[e] = 1.f / (1.f + expf(-l));
        const float k = p[e] + vj_ld<float>(a.bias + (uint64_t)e * 4u);
        if (__builtin_isnan(k)) p[e] = k;
        key[e] = __builtin_isnan(k) ? __builtin_inff() : k;
        alive[e] = true;
    }
    float top[kPreK];
    const uint32_t W = a.N / 32u;
    for (uint32_t r = 0; r < kPreK; ++r) {
        float bk = -__builtin_inff(); uint32_t be = 0xffffffffu;
        for (uint32_t e = 0; e < kPreE; ++e)
            if (alive[e] && (be == 0xffffffffu || key[e] > bk || (key[e] == bk && e < be))) { bk = key[e]; be = e; }
        alive[be] = false;
        vj_st<uint32_t>(a.ids + ((uint64_t)t * kPreK + r) * 4u, be);
        top[r] = p[be];
        VJ_G(uint32_t, a.bitmap)[be * W + (t >> 5)] |= (1u << (t & 31u));
    }
    float s = 0.f;
    for (int j = 0; j < 16; ++j) s += top[j];
    for (int j = 0; j < 16; ++j) vj_st<float>(a.w + ((uint64_t)t * kPreK + j) * 4u, top[j] / fmaxf(s, 6.103515625e-5f) * a.scale);
}
#endif

VJ_FI void vj_plan_v2_count(const VjHy41MoeArgs& a, uint32_t e, uint32_t& n, uint32_t* pc) {
    n = 0;
    const uint32_t W = a.N / 32u;
    const uint64_t b = a.bitmap + (uint64_t)e * W * 4u;
    for (uint32_t i = 0; i < W; ++i) n += __builtin_popcount(vj_ld<uint32_t>(b + (uint64_t)i * 4u));
    const uint32_t rem = n & 7u;
    pc[0] = n / 8u + (rem > 4u);
    pc[1] = (uint32_t)(rem == 3u || rem == 4u);
    pc[2] = (uint32_t)(rem == 2u);
    pc[3] = (uint32_t)(rem == 1u);
}

// PAIR (plan v3): the full tiles of 8 of an expert stand in pairs, 2p and 2p + 1, in front (first[0] is even); an odd last one goes to task single.
template <bool PAIR = false> VJ_FI void vj_plan_v2_write(const VjHy41MoeArgs& a, uint32_t e, uint32_t n, const uint32_t* pc, const uint32_t* first, uint32_t single = 0u) {
    const uint32_t W = a.N / 32u, rem = n & 7u;
    const uint64_t b = a.bitmap + (uint64_t)e * W * 4u;
    for (uint32_t c = 0; c < 4u; ++c)
        for (uint32_t i = 0; i < pc[c]; ++i) {
            const uint32_t to = PAIR && c == 0u && (i | 1u) == pc[0] ? single : first[c] + i;
            if (to < a.cap[c]) vj_st<uint32_t>(a.expert[c] + (uint64_t)to * 4u, e);
        }
    uint32_t k = 0;
    const uint32_t full = n & ~7u, rc = pc[1] ? 1u : pc[2] ? 2u : pc[3] ? 3u : 0u;
    for (uint32_t i = 0; i < W; ++i) {
        uint32_t m = vj_ld<uint32_t>(b + (uint64_t)i * 4u);
        while (m) {
            const uint32_t t = i * 32u + __builtin_ctz(m); m &= m - 1u;
            const uint32_t c = k < full ? 0u : rc, slot = k & 7u, task = PAIR && c == 0u && ((k >> 3) | 1u) == pc[0] ? single : first[c] + (c ? 0u : (k >> 3));
            if (task < a.cap[c]) {
                vj_st<uint32_t>(a.token[c] + ((uint64_t)task * vj_c4_t(c) + slot) * 4u, t);
                const uint64_t idp = a.ids + (uint64_t)t * 64u;
                uint32_t j = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const VjU4 v = vj_ld<VjU4>(idp + q * 16u);
                    if (v.x == e) j = q * 4;
                    if (v.y == e) j = q * 4 + 1;
                    if (v.z == e) j = q * 4 + 2;
                    if (v.w == e) j = q * 4 + 3;
                }
                vj_st<uint32_t>(a.map + ((uint64_t)t * kPreK + j) * 4u, vj_map(c, task, slot));
            }
            ++k;
        }
        vj_st<uint32_t>(b + (uint64_t)i * 4u, 0u);
    }
    if (n) {
        const uint32_t c = rc, T = vj_c4_t(c), task = PAIR && c == 0u && (pc[0] & 1u) ? single : first[c] + (c ? 0u : pc[0] - 1u);
        if (task < a.cap[c])
            for (uint32_t s_i = (c || rem) ? rem : 8u; s_i < T; ++s_i)
                vj_st<uint32_t>(a.token[c] + ((uint64_t)task * T + s_i) * 4u, kPreNone);
    }
}

VJ_FI void vj_gather_all_body(const VjHy41MoeArgs& a) {
#ifdef VJ_EMU
    const VjU4 cnt = vj_ld<VjU4>(a.count);
#else
    const VjU4 cnt = *(const __attribute__((address_space(4))) VjU4*)a.count;
#endif
    const uint32_t o1 = cnt.x, o2 = o1 + cnt.y, o3 = o2 + cnt.z, tot = o3 + cnt.w;
    const uint32_t k = (blockIdx.x % 6u) * 256u + threadIdx.x;
    const uint32_t stride = a.cls;
    for (uint32_t gt = blockIdx.x / 6u; gt < tot; gt += stride) {
        uint32_t c, task;
        if (gt < o1) { c = 0; task = gt; }
        else if (gt < o2) { c = 1; task = gt - o1; }
        else if (gt < o3) { c = 2; task = gt - o2; }
        else { c = 3; task = gt - o3; }
        const uint32_t T = vj_c4_t(c);
        const uint64_t tok = a.token[c] + (uint64_t)task * T * 4u;
        const uint64_t x = a.x[c] + ((uint64_t)task * 1536u + k) * T * 4u;
        if (c == 0) {
            float v[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) { const uint32_t t = vj_ld<uint32_t>(tok + s * 4u); v[s] = t == kPreNone ? 0.f : vj_ld<float>(a.u + ((uint64_t)t * 1536u + k) * 4u); }
            vj_st<VjF4>(x, VjF4{v[0], v[1], v[2], v[3]});
            vj_st<VjF4>(x + 16u, VjF4{v[4], v[5], v[6], v[7]});
        } else if (c == 1) {
            float v[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) { const uint32_t t = vj_ld<uint32_t>(tok + s * 4u); v[s] = t == kPreNone ? 0.f : vj_ld<float>(a.u + ((uint64_t)t * 1536u + k) * 4u); }
            vj_st<VjF4>(x, VjF4{v[0], v[1], v[2], v[3]});
        } else if (c == 2) {
            const uint32_t t0 = vj_ld<uint32_t>(tok), t1 = vj_ld<uint32_t>(tok + 4u);
            vj_st<float>(x, t0 == kPreNone ? 0.f : vj_ld<float>(a.u + ((uint64_t)t0 * 1536u + k) * 4u));
            vj_st<float>(x + 4u, t1 == kPreNone ? 0.f : vj_ld<float>(a.u + ((uint64_t)t1 * 1536u + k) * 4u));
        } else {
            const uint32_t t0 = vj_ld<uint32_t>(tok);
            vj_st<float>(x, t0 == kPreNone ? 0.f : vj_ld<float>(a.u + ((uint64_t)t0 * 1536u + k) * 4u));
        }
    }
}

VJ_FI void vj_act_all_body(const VjHy41ActAllArgs& a) {
#ifdef VJ_EMU
    const VjU4 cnt = vj_ld<VjU4>(a.count);
#else
    const VjU4 cnt = *(const __attribute__((address_space(4))) VjU4*)a.count;
#endif
    const uint32_t o1 = cnt.x, o2 = o1 + cnt.y, o3 = o2 + cnt.z, tot = o3 + cnt.w;
    const uint32_t stride = a.stride;
    for (uint32_t gt = blockIdx.x; gt < tot; gt += stride) {
        uint32_t c, task;
        if (gt < o1) { c = 0; task = gt; }
        else if (gt < o2) { c = 1; task = gt - o1; }
        else if (gt < o3) { c = 2; task = gt - o2; }
        else { c = 3; task = gt - o3; }
        const uint32_t T = vj_c4_t(c);
        const uint64_t half = (uint64_t)a.cap[c] * T * 512u * 4u;
        const uint64_t base = (uint64_t)task * T * 512u * 4u;
        const uint32_t n_vec = (T * 512u) >> 2;
        for (uint32_t vi = threadIdx.x; vi < n_vec; vi += 256u) {
            const uint64_t off = base + (uint64_t)vi * 16u;
            const VjF4 g = vj_ld<VjF4>(a.d[c] + off);
            const VjF4 v = vj_ld<VjF4>(a.d[c] + half + off);
            float o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float gv = g[k], vv = v[k];
                if (a.clamp > 0.f) { gv = fminf(gv, a.clamp); vv = fminf(fmaxf(vv, -a.clamp), a.clamp); }
                o[k] = gv / (1.f + expf(-gv)) * vv;
            }
            vj_st<VjF4>(a.a[c] + off, VjF4{o[0], o[1], o[2], o[3]});
        }
    }
}

VJ_FI void vj_combine_v2_body(const VjHy41MoeArgs& a) {
    const uint32_t r = blockIdx.x * 256u + threadIdx.x;
    const uint32_t g = blockIdx.y >> 3, i = (blockIdx.y & 7u) * 4u;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma nounroll
    for (uint32_t j = 0; j < kPreK; ++j) {
        float v[4], w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t t = g * 32u + i + q;
            const uint32_t m = vj_ld<uint32_t>(a.map + ((uint64_t)t * kPreK + j) * 4u), c = m >> 28;
            w[q] = vj_ld<float>(a.w + ((uint64_t)t * kPreK + j) * 4u);
            v[q] = vj_ld<float>(a.d[c] + (((uint64_t)((m >> 4) & 0xffffffu) * vj_c4_t(c) + (m & 15u)) * 1536u + r) * 4u);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) s[q] += w[q] * v[q];
    }
    vj_st<VjF4>(a.out + (((uint64_t)g * 1536u + r) * 32u + i) * 4u, VjF4{s[0], s[1], s[2], s[3]});
}

#if !defined(VJ_EMU) && !defined(VJ_MOE_LIB)
extern "C" __global__ VJ_WG(64) void vj_hy41_pre_router_v2(VjHy41MoeArgs a) {
    __shared__ float top[kPreK];
    const uint32_t t = blockIdx.x, lane = threadIdx.x;
    float p[8], key[8];
    uint32_t alive = 0xffu;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t e = lane * 8u + i;
        const float l = vj_ld<float>(a.logits + ((uint64_t)t * kPreE + e) * 4u);
        p[i] = 1.f / (1.f + expf(-l));
        const float k = p[i] + vj_ld<float>(a.bias + (uint64_t)e * 4u);
        if (__builtin_isnan(k)) p[i] = k;
        key[i] = __builtin_isnan(k) ? __builtin_inff() : k;
    }
    const uint32_t W = a.N / 32u;
#pragma nounroll
    for (uint32_t r = 0; r < kPreK; ++r) {
        float bk = -__builtin_inff(); uint32_t be = 0xffffffffu;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (alive & (1u << i)) {
                const uint32_t e = lane * 8u + i;
                if (be == 0xffffffffu || key[i] > bk || (key[i] == bk && e < be)) { bk = key[i]; be = e; }
            }
        }
#pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const float ok = __shfl_xor(bk, off);
            const uint32_t oe = __shfl_xor(be, off);
            if (oe != 0xffffffffu && (be == 0xffffffffu || ok > bk || (ok == bk && oe < be))) { bk = ok; be = oe; }
        }
        if ((be >> 3) == lane) {
            const uint32_t idx = be & 7u;
            alive &= ~(1u << idx);
            vj_st<uint32_t>(a.ids + ((uint64_t)t * kPreK + r) * 4u, be);
            top[r] = p[idx];
            __hip_atomic_fetch_or(VJ_G(uint32_t, a.bitmap) + be * W + (t >> 5), 1u << (t & 31u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (lane < kPreK) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) s += top[j];
        vj_st<float>(a.w + ((uint64_t)t * kPreK + lane) * 4u, top[lane] / fmaxf(s, 6.103515625e-5f) * a.scale);
    }
}
extern "C" __global__ VJ_WG(512) void vj_hy41_pre_plan_v2(VjHy41MoeArgs a) {
    __shared__ uint32_t s[2][kPreE][4];
    const uint32_t e = threadIdx.x;
    uint32_t n = 0, pc[4];
    vj_plan_v2_count(a, e, n, pc);
#pragma unroll
    for (int c = 0; c < 4; ++c) s[0][e][c] = pc[c];
    __syncthreads();
    uint32_t cur = 0;
    for (uint32_t h = 1; h < kPreE; h *= 2, cur ^= 1) {
#pragma unroll
        for (int c = 0; c < 4; ++c) s[cur ^ 1][e][c] = s[cur][e][c] + (e >= h ? s[cur][e - h][c] : 0u);
        __syncthreads();
    }
    uint32_t first[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        first[c] = s[cur][e][c] - pc[c];
        if (e == kPreE - 1) {
            const uint32_t tot = s[cur][e][c];
            vj_st<uint32_t>(a.count + (uint64_t)c * 4u, tot < a.cap[c] ? tot : a.cap[c]);
        }
    }
    if (e == kPreE - 1) vj_st<uint32_t>(a.count + 16u, 0u);
    vj_plan_v2_write(a, e, n, pc, first);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_gather_all(VjHy41MoeArgs a) { vj_gather_all_body(a); }
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_act_all(VjHy41ActAllArgs a) { vj_act_all_body(a); }
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_combine_v2(VjHy41MoeArgs a) { vj_combine_v2_body(a); }
#endif
