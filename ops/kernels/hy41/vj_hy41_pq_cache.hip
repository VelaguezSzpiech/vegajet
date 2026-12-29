// Hy4.1 batched prefill, lane pq: products of the attention core (scores and values) as even streams, like vj_hy41_pq_gemm.hip.
// The weights are FP16 rows of the cache, x is qh (scores) or e (values), 32 tokens per column. Before, 1408 or 264 equal groups met 1200 or 240
// places, so a second round was mostly empty.
//   scores: line of tiles (64 positions x 32 columns), 18 per row block (group, head, 64 positions); who arrives last at a row block joins the parts,
//           forms e, m, z as vj_hy41_pre_score_v2 does, and who finishes the last row block of (group, head) forms f
//   values: line of tiles (64 latent columns x 32 positions), units per row block (group, head, 64 columns); sums of 64 positions are multiplied by f
//           and collected in the wave's own place; who arrives last adds the places in order
#define VJ_ATTN_LIB
#include "vj_hy41_prefill_attn.hip"
#ifdef VJ_EMU
#define VJ_FENCE()
#else
#define VJ_FENCE() __builtin_amdgcn_sched_barrier(0)
#endif
struct VjHy41PqCacheArgs { uint64_t qh, cache, sinks, e, mz, f, count, lat, scratch, cnt; uint32_t pos, nh, W, sparse, groups, workers, parts_max, units; };
VJ_FI uint32_t vj_pqc_first(const VjHy41PqCacheArgs& a, uint32_t G) { const uint32_t p = a.pos + G * 32; return a.sparse || p < 512 ? 0 : p - 512; }
// kCols FP16 weights per lane: VAL = the same column of as many positions, else columns of one position
template <bool SP, bool VAL> struct VjPqHalf {
    static constexpr int kCols = VAL && !SP ? 4 : 8, kWords = VAL && !SP ? 4 : SP == VAL ? 4 : 8; static constexpr bool kPacked = SP == VAL;      // columns per load step
    uint32_t r[kWords];
    VJ_FI void load(uint64_t at) {
        if constexpr (SP && VAL) { const VjU2 p = vj_ld<VjU2>(at), q = vj_ld<VjU2>(at + 576u * 8u); r[0] = p.x; r[1] = p.y; r[2] = q.x; r[3] = q.y; }
        else if constexpr (!SP && !VAL) { const VjU4 p = vj_ld<VjU4>(at); r[0] = p.x; r[1] = p.y; r[2] = p.z; r[3] = p.w; }
        else {
#pragma unroll
            for (int i = 0; i < kCols; ++i) r[i] = vj_ld<uint16_t>(at + i * (VAL ? 1152u : 8u));
        }
    }
    VJ_FI float get(int i) const { if constexpr (kPacked) return vj_h2f(r[i >> 1] >> (16 * (i & 1))); else return vj_h2f(r[i]); }
};
// n blocks of kCols columns. at(k): address of the weights of block k, seen from the start. Every column is touched before the next one is asked for.
template <bool SP, bool VAL, class At> VJ_FI void vj_pqc_run(float* acc, uint64_t x, uint32_t n, At at) {
    constexpr int C = VjPqHalf<SP, VAL>::kCols; const auto S = [](uint64_t p) { return *(VjScalarPtr)p; };
    VjF16 a = S(x), e = S(x + 64u); VjPqHalf<SP, VAL> next; next.load(at(0));
#pragma nounroll
    for (uint32_t k = 0; k < n; ++k) {
        const bool more = k + 1 < n; const uint64_t xn = more ? x + C * 128u : x;
        VJ_FENCE();
        const VjPqHalf<SP, VAL> q = next; next.load(at(more ? k + 1 : k));
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float v = q.get(c); const uint64_t nx = c < C - 1 ? x + (c + 1) * 128u : xn;
            VJ_FENCE();
            acc[0] += v * a[0]; acc[16] += v * e[0];
            VJ_FENCE();
            const VjF16 b = S(nx), d = S(nx + 64u);
            VJ_FENCE();
#pragma unroll
            for (int t = 1; t < 16; ++t) acc[t] += v * a[t];
#pragma unroll
            for (int t = 1; t < 16; ++t) acc[16 + t] += v * e[t];
            a = b; e = d;
        }
        x = xn;
    }
    VJ_FENCE();
}
VJ_FI void vj_pqc_put(uint64_t p, const float* s) {
#pragma unroll
    for (int i = 0; i < 32; i += 4) vj_st<VjF4>(p + 4 * i, VjF4{s[i], s[i + 1], s[i + 2], s[i + 3]});
}
VJ_FI void vj_pqc_join(uint64_t s, uint32_t parts, float* acc) {        // places 8 KB apart
    VjF4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = vj_ld<VjF4>(s + 16 * i);
    for (uint32_t p = 1; p < parts; ++p) { s += 8192u;
#pragma unroll
        for (int h = 0; h < 8; h += 4) { VJ_FENCE();                      // sixteen registers at a time
#pragma unroll
            for (int i = h; i < h + 4; ++i) v[i] += vj_ld<VjF4>(s + 16 * i); } }
    VJ_FENCE();
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = v[i >> 2][i & 3];
}
// f of one (group, head) for all row blocks, lanes 0..31 = tokens; same as vj_score_join
VJ_FI void vj_pqc_factors(const VjHy41PqCacheArgs& a, uint32_t g, uint32_t t) {
    if (t >= 32) return; const uint32_t h = g % a.nh; const uint64_t q = a.mz + (uint64_t)g * a.W * 256 + 4 * t;
    const float sink = vj_ld<float>(a.sinks + 4 * h); float top = sink, z = 0;
    for (uint32_t w = 0; w < a.W; ++w) top = fmaxf(top, vj_ld<float>(q + w * 256));
    for (uint32_t w = 0; w < a.W; ++w) z += vj_ld<float>(q + w * 256 + 128) * expf(vj_ld<float>(q + w * 256) - top);
    const float inv = 1.f / (z + expf(sink - top));
    for (uint32_t w = 0; w < a.W; ++w) vj_st<float>(a.f + (((uint64_t)g * a.W + w) * 32 + t) * 4, expf(vj_ld<float>(q + w * 256) - top) * inv);
}
template <class Args, class Arrive> VJ_FI void vj_pq_score(Args args, uint32_t lane, uint32_t id, Arrive arrive) {
    constexpr uint32_t U = 18; uint32_t t, t1;
    { const auto& a = args(); const uint32_t T = a.groups * a.nh * a.W * U; t = id * T / a.workers; t1 = (id + 1) * T / a.workers; }
    while (t < t1) {
        const uint32_t r = t / U, o = t - r * U, n = U - o < t1 - t ? U - o : t1 - t; t += n;
        float s[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) s[i] = 0.f;
        {
            const auto& a = args(); const uint32_t g = r / a.W, w = r - g * a.W, G = g / a.nh, p0 = a.pos + G * 32, pos = vj_pqc_first(a, G) + w * 64 + lane, seen = pos < p0 + 31 ? pos : p0 + 31;   // rows behind the batch may lie outside the cache
            const uint64_t x = a.qh + ((uint64_t)g * 576 + o * 32) * 128;
            if (a.sparse) { const uint64_t c = a.cache + vj_cell(seen, 0, 1) * 2 + o * 256u; vj_pqc_run<true, false>(s, x, n * 4, [&](uint32_t k) { return c + k * 64u; }); }
            else { const uint64_t c = a.cache + vj_cell(seen, 0, 0) * 2 + o * 64u; vj_pqc_run<false, false>(s, x, n * 4, [&](uint32_t k) { return c + k * 16u; }); }
        }
        const auto& a = args(); const uint32_t W = a.workers, T = a.groups * a.nh * a.W * U, f = ((r * U + 1) * W - 1) / T, parts = ((r + 1) * U * W - 1) / T - f + 1;
        if (parts > 1) {
            const uint64_t at = a.scratch + ((uint64_t)(r * a.parts_max) * 64u + lane) * 128u;
            vj_pqc_put(at + (uint64_t)(id - f) * 8192u, s);
            if (arrive(a.cnt + r * 4u, parts) != parts) continue;
            vj_pqc_join(at, parts, s);
        }
        const uint32_t g = r / a.W, w = r - g * a.W, G = g / a.nh, p0 = a.pos + G * 32, pos = vj_pqc_first(a, G) + w * 64 + lane;
        const uint64_t out = a.e + ((uint64_t)r * 64 + lane) * 128, q = a.mz + (uint64_t)r * 256;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = pos <= p0 + i && (a.sparse || pos + 512 > p0 + i) ? s[i] * (1.f / 16.f) : kVjUnseen, mt = vj_wmax(v), et = v > kVjUnseen ? expf(v - mt) : 0.f, zt = vj_wsum(et);
            s[i] = et;
            if (lane == 0) { vj_st<float>(q + 4 * i, mt); vj_st<float>(q + 128 + 4 * i, zt); }
        }
        vj_pqc_put(out, s);
        if (arrive(a.count + g * 4u, a.W) == a.W) vj_pqc_factors(a, g, lane);
    }
}
template <bool SP, class Args, class Arrive> VJ_FI void vj_pq_values(Args args, uint32_t lane, uint32_t id, Arrive arrive) {
    uint32_t t, t1;
    { const auto& a = args(); const uint32_t T = a.groups * a.nh * 8u * a.units; t = id * T / a.workers; t1 = (id + 1) * T / a.workers; }
    while (t < t1) {
        uint32_t r, o, n;
        { const uint32_t U = args().units; r = t / U; o = t - r * U; n = U - o < t1 - t ? U - o : t1 - t; }
        const auto share = [&](const VjHy41PqCacheArgs& a, uint32_t& f) { const uint32_t U = a.units, W = a.workers, T = a.groups * a.nh * 8u * U; f = ((r * U + 1) * W - 1) / T; return ((r + 1) * U * W - 1) / T - f + 1; };   // parts of this row block, f = its first wave
        t += n;
        bool wrote = false; uint32_t end = o + n;
        { const auto& a = args(); const uint32_t G = (r >> 3) / a.nh, valid = ((a.pos + G * 32 - vj_pqc_first(a, G)) >> 5) + 1; end = end < valid ? end : valid; }      // positions behind the batch may lie outside the cache
        while (o < end) {
            const uint32_t m = end - o < 2 - (o & 1) ? end - o : 2 - (o & 1);          // to the end of these 64 positions
            float s[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) s[i] = 0.f;
            const uint32_t g = r >> 3, d = (r & 7) * 64 + lane;
            {
                const auto& a = args(); const uint32_t G = g / a.nh, first = vj_pqc_first(a, G), pos = first + o * 32;
                const uint64_t x = a.e + ((uint64_t)g * a.W * 64 + o * 32) * 128;
                if constexpr (SP) { const uint64_t c = a.cache + vj_cell(pos, d, 1) * 2; vj_pqc_run<true, true>(s, x, m * 4, [&](uint32_t k) { return c + k * 9216u; }); }
                else { const uint64_t c = a.cache + d * 2; vj_pqc_run<false, true>(s, x, m * 8, [&](uint32_t k) { return c + ((pos + k * 4) & 1023u) * 1152u; }); }
            }
            const auto& a = args(); const VjScalarPtr fp = (VjScalarPtr)(a.f + ((uint64_t)g * a.W + (o >> 1)) * 128); const VjF16 f0 = fp[0], f1 = fp[1];
            uint32_t f; share(a, f); const uint64_t mine = a.scratch + ((uint64_t)(r * a.parts_max + id - f) * 64u + lane) * 128u;
#pragma unroll
            for (int i = 0; i < 16; ++i) { s[i] *= f0[i]; s[16 + i] *= f1[i]; }
            if (wrote) {
#pragma unroll
                for (int h = 0; h < 32; h += 16) { VJ_FENCE();
#pragma unroll
                    for (int i = h; i < h + 16; i += 4) { const VjF4 p = vj_ld<VjF4>(mine + 4 * i);
#pragma unroll
                        for (int j = 0; j < 4; ++j) s[i + j] += p[j]; } }
                VJ_FENCE();
            }
            vj_pqc_put(mine, s); wrote = true; o += m;
        }
        const auto& a = args(); const uint64_t at = a.scratch + ((uint64_t)(r * a.parts_max) * 64u + lane) * 128u; uint32_t f; const uint32_t parts = share(a, f);
        float s[32];
        if (!wrote) {
#pragma unroll
            for (int i = 0; i < 32; ++i) s[i] = 0.f;
            vj_pqc_put(at + (uint64_t)(id - f) * 8192u, s);
        }
        if (parts > 1 && arrive(a.cnt + r * 4u, parts) != parts) continue;
        vj_pqc_join(at, parts, s);
        vj_pqc_put(a.lat + ((uint64_t)r * 64 + lane) * 128, s);
    }
}
#ifndef VJ_EMU
#define VJ_PQC_KERNEL(NAME, BODY) extern "C" __global__ VJ_WG(64) void NAME(VjHy41PqCacheArgs) { \
    typedef const __attribute__((address_space(4))) VjHy41PqCacheArgs* P; const P ka = (P)__builtin_amdgcn_kernarg_segment_ptr(); \
    BODY([ka]() -> const VjHy41PqCacheArgs& { P p = ka; __asm__ volatile("" : "+s"(p)); return *(const VjHy41PqCacheArgs*)p; }, threadIdx.x, blockIdx.x, [](uint64_t p, uint32_t parts) { \
        auto* c = (__attribute__((address_space(1))) uint32_t*)p; uint32_t n = 0; __syncthreads(); \
        if (threadIdx.x == 0) { n = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u; if (n == parts) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } \
        return __builtin_amdgcn_readfirstlane(n); }); }
VJ_PQC_KERNEL(vj_hy41_pq_score, vj_pq_score)
VJ_PQC_KERNEL(vj_hy41_pq_values_window, vj_pq_values<false>)
VJ_PQC_KERNEL(vj_hy41_pq_values_sparse, vj_pq_values<true>)
#endif
