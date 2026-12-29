// Hyper connection sites with 8 mixes, second form (switch --sites2). Same sums in the same order as vj_hy41_prefill_attn.hip, so the same bits; what changed is only when the reads are issued.
// Trace64a: mix took 66 us with 8 mixes, 44 with 4, 16 with none: 32 dependent reads of the mixing matrix and 54 dependent rounds of partial sums in the last group.
// Here the matrix comes four rows at a time, the first four with the stream (eight rounds), out reads its 32 rows at once, and the last group sums with all four waves, 48 reads at a time.
// The rows of the summed output were read behind one branch each, eight rounds in part and in mix; here one round.
#define VJ_ATTN_LIB
#include "vj_hy41_prefill_attn.hip"
#ifndef VJ_EMU
__shared__ uint32_t vj_s2_n;
// The 48 partial sums at p, 128 bytes apart, added in index order; all reads issued before the first sum.
VJ_FI float vj_s2_sum48(uint64_t p) {
    float v[48], s = 0.f;
#pragma unroll
    for (int i = 0; i < 48; ++i) v[i] = vj_ld<float>(p + 128 * i);
#pragma unroll
    for (int i = 0; i < 48; ++i) s += v[i];
    return s;
}
// Wave 0 counts, all waves learn whether this group is the last one of G. The release covers the partial sums stored before.
VJ_FI bool vj_s2_last(const VjHy41PreSiteParArgs& a, uint32_t which) {
    if (threadIdx.x == 0) vj_s2_n = __hip_atomic_fetch_add((__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u + which, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __syncthreads();
    return vj_uniform(vj_s2_n) == 48u;
}
VJ_FI void vj_s2_clear(const VjHy41PreSiteParArgs& a, uint32_t which) {
    if (threadIdx.x == 0) __hip_atomic_store((__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u + which, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// The eight rows of the summed output of this lane, in one round (part[0] only: the builder keeps the old kernels for anything else).
VJ_FI void vj_s2_rows(const VjHy41PreSiteParArgs& a, uint32_t c0, uint32_t t, float* y) {
    const uint64_t p = a.part[0] + (((uint64_t)blockIdx.y * 3072 + c0) * 32 + t) * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = vj_ld<float>(p + 128 * i);
}
struct VjS2Rows { VjF16 q[4]; };
VJ_FI VjS2Rows vj_s2_load4(uint64_t f) { return {{*(VjScalarPtr)f, *(VjScalarPtr)(f + 49152), *(VjScalarPtr)(f + 98304), *(VjScalarPtr)(f + 147456)}}; }
// Lanes 0 to 31 hold columns 0 to 7 of the row, the others 8 to 15. Two branches with an empty asm at both ends, otherwise the compiler joins them to one indexed read (984 selections).
VJ_FI void vj_s2_mac4(const VjS2Rows& r, uint32_t h, const float* x, float* m) {
    if (h == 0) {
        __asm__ volatile("; lanes 0 to 31");
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) m[q] += r.q[q][i] * x[i];
        __asm__ volatile("; end of lanes 0 to 31" : "+v"(m[0]), "+v"(m[1]), "+v"(m[2]), "+v"(m[3]));
    } else {
        __asm__ volatile("; lanes 32 to 63");
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) m[q] += r.q[q][8 + i] * x[i];
        __asm__ volatile("; end of lanes 32 to 63" : "+v"(m[0]), "+v"(m[1]), "+v"(m[2]), "+v"(m[3]));
    }
}
VJ_FI void vj_s2_mix_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31, c0 = blockIdx.x * 64 + w * 16 + h * 8;
    const bool add = a.part[0] != 0;
    float m[8] = {}, ss[4] = {}, yv[8] = {}, inv1 = 0.f;
    if (add) {
        inv1 = vj_ld<float>(vj_spar_grp(a, G) + (48ull * 32 + t) * 4);
        const uint64_t pn = a.post_norm + (uint64_t)c0 * 4; const VjF4 p0 = vj_ld<VjF4>(pn), p1 = vj_ld<VjF4>(pn + 16);
        vj_s2_rows(a, c0, t, yv);
#pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = yv[i] * (i < 4 ? p0[i & 3] : p1[i & 3]);
    }
#pragma nounroll
    for (int k = 0; k < 4; ++k) {
        const uint64_t at = a.streams + ((((uint64_t)G * 4 + k) * 3072 + c0) * 32 + t) * 4;
        uint64_t f = a.fn + (uint64_t)(k * 3072 + vj_uniform(blockIdx.x * 64 + w * 16)) * 4;
        float x[8];
        const float pw = add ? vj_ld<float>(a.post + ((uint64_t)G * 128 + k * 32 + t) * 4) : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = vj_ld<float>(at + 128 * i);
        VjS2Rows r = vj_s2_load4(f);            // travels with the stream
        if (add) {
            const float wk = pw * inv1;
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] += yv[i] * wk;
#pragma unroll
            for (int i = 0; i < 8; ++i) vj_st<float>(at + 128 * i, x[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[i & 3] += x[i] * x[i];
        vj_s2_mac4(r, h, x, m);
        __asm__ volatile("" : "+s"(f) : "v"(m[0]), "v"(m[1]), "v"(m[2]), "v"(m[3]));      // the second four rows behind the first: 128 scalar registers do not exist
        r = vj_s2_load4(f + 196608);
        vj_s2_mac4(r, h, x, m + 4);
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) vj_spar_lds[w][q][lane] = m[q];
    vj_spar_lds[w][8][lane] = (ss[0] + ss[1]) + (ss[2] + ss[3]);
}
VJ_FI void vj_s2_out_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, w = threadIdx.x >> 6, lane = threadIdx.x & 63, t = lane & 31, c0 = blockIdx.x * 64 + w * 16 + (lane >> 5) * 8;
    const uint64_t pbase = vj_spar_grp(a, G) + 481ull * 128, at = a.streams + (((uint64_t)G * 12288 + c0) * 32 + t) * 4, o = a.out + (((uint64_t)G * 3072 + c0) * 32 + t) * 4;
    float pre[4], x[4][8], c[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        pre[k] = vj_ld<float>(pbase + ((uint64_t)k * 32 + t) * 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[k][i] = vj_ld<float>(at + k * 3072ull * 128 + 128 * i);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float cv = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) cv += x[k][i] * pre[k];
        ss += cv * cv; c[i] = cv;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) vj_st<float>(o + 128 * i, c[i]);
    vj_spar_lds[w][0][lane] = ss;
}
VJ_FI void vj_s2_part_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t w = threadIdx.x >> 6, lane = threadIdx.x & 63;
    float y[8], ss = 0.f; vj_s2_rows(a, blockIdx.x * 64 + w * 16 + (lane >> 5) * 8, lane & 31, y);
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += y[i] * y[i];
    vj_spar_lds[w][0][lane] = ss;
}
// Wave w, half h: mix w + 4 h. Every lane sums the norm itself, that is one round of reads and saves a meeting.
VJ_FI void vj_s2_mix_join(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31, q = w + 4 * h;
    const uint64_t gbase = vj_spar_grp(a, G), mbase = gbase + 49ull * 128, pbase = gbase + 481ull * 128;
    const float ss = vj_s2_sum48(mbase + 8ull * 48 * 128 + 4 * t);
    uint64_t mb = mbase; __asm__ volatile("" : "+v"(mb) : "v"(ss));      // the second 48 reads behind the first: registers
    const float mk = vj_s2_sum48(mb + (uint64_t)q * 48 * 128 + 4 * t);
    const float inv = vj_rinv(ss / 12288.f + 1e-5f);
    const float sg = vj_sigm(mk * inv * vj_ld<float>(a.scale + 4 * h) + vj_ld<float>(a.base + 4 * q));
    if (h) vj_st<float>(a.post + ((uint64_t)G * 128 + w * 32 + t) * 4, sg * 2.f + 1e-6f);
    else vj_st<float>(pbase + ((uint64_t)w * 32 + t) * 4, sg + 1e-6f);
}
VJ_FI void vj_s2_norm_join(uint64_t base) {            // 48 partial sums at base, the factor behind them
    if (threadIdx.x >= 32) return;
    vj_st<float>(base + (48ull * 32 + threadIdx.x) * 4, vj_rinv(vj_s2_sum48(base + 4 * threadIdx.x) / 3072.f + 1e-5f));
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_norm_v2(VjHy41PreSiteParArgs a) {      // the factors as vectors: 230 instructions of selection less
    const uint32_t G = blockIdx.y, w = threadIdx.x >> 6, lane = threadIdx.x & 63, t = lane & 31, c0 = blockIdx.x * 64 + w * 16 + (lane >> 5) * 8;
    const float inv = vj_ld<float>(vj_spar_grp(a, G) + ((485ull + 48) * 32 + t) * 4);
    const uint64_t n = a.next_norm + (uint64_t)c0 * 4, o = a.out + (((uint64_t)G * 3072 + c0) * 32 + t) * 4; const VjF4 n0 = vj_ld<VjF4>(n), n1 = vj_ld<VjF4>(n + 16);
    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = vj_ld<float>(o + 128 * i);
#pragma unroll
    for (int i = 0; i < 8; ++i) vj_st<float>(o + 128 * i, c[i] * inv * (i < 4 ? n0[i & 3] : n1[i & 3]));
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_part_v2(VjHy41PreSiteParArgs a) {
    vj_s2_part_body(a); __syncthreads(); vj_spar_part_store(a);
    if (!vj_s2_last(a, 0)) return;
    vj_s2_norm_join(vj_spar_grp(a, blockIdx.y)); vj_s2_clear(a, 0);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_mix_v2(VjHy41PreSiteParArgs a) {
    vj_s2_mix_body(a); __syncthreads(); vj_spar_mix_store(a);
    if (!vj_s2_last(a, 1)) return;
    vj_s2_mix_join(a); vj_s2_clear(a, 1);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_out_v2(VjHy41PreSiteParArgs a) {
    vj_s2_out_body(a); __syncthreads(); vj_spar_out_store(a);
    if (!vj_s2_last(a, 2)) return;
    vj_s2_norm_join(vj_spar_grp(a, blockIdx.y) + 485ull * 128); vj_s2_clear(a, 2);
}
#endif
