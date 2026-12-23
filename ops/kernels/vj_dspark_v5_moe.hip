// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4.hiph"

namespace vjdsparkv5 {
using namespace vjdsparkv3;

V3_DEV unsigned block_mul(unsigned x, unsigned y) {
#ifdef VJ_CPU_EMU
    return x*y;
#else
    // InstCombine widens __umul24 on the row induction variable.
    unsigned result;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(result) : "s"(y), "v"(x));
    return result;
#endif
}

// Each half is a pair of dot8 operands. Use the same cached b64 primitive
// as the scale/sum pair; Q3 weights remain single non-temporal b96 loads.
V3_DEV U4 pair_load(uint64_t base, unsigned j) {
    const uint64_t lo = raw_b64(base,16*j), hi = raw_b64(base+8,16*j);
    return U4{unsigned(lo),unsigned(lo>>32),unsigned(hi),unsigned(hi>>32)};
}

// X-fast: issue all queries for one output tile close together so repeated
// experts and especially the shared W4 bank can hit L2 across queries.
// At most 5120 x 1024 / 32 = 163840 blocks per matrix.
// Keep the V3 row-dependent FMA order, but never scan other queries' routes.
V4_ENTRY void vj_dspark_v5_gu(DraftBatchV3 batch) {
    const auto a = batch.get<GateUpArgs>(blockIdx.x >> 2);
    const unsigned slot = blockIdx.x & 3u, b = blockIdx.y;
    const unsigned t = threadIdx.x, l = t & 31u, nb = a.inter / 32;
    if (!blockIdx.x && !blockIdx.y && !t)
        for (unsigned q = 0; q < batch.n; ++q)
            invalid_ids_v3(batch.get<GateUpArgs>(q).ids,3,a.experts,a.status);
    const bool shared = slot == 3;
    const unsigned id = shared ? 0 : at<const unsigned>(a.ids)[slot];
    if (!shared && id >= a.experts) { w4_drain_all(); return; }
    const unsigned n = a.dim / 32, steps = (n+31)/32;
    __shared__ Cmp4 code[160];
    __shared__ F2H scale[160];
    __shared__ float gate[32], up[32];
    if (t < n) {
        const U4 x = pair_load(a.x,t);
        code[t] = shared ? Cmp4{x.x,x.y,x.z,x.w} : q3_compact(x);
        scale[t] = ld_f2(a.xs,t);
    }
    __syncthreads();
    const uint64_t gw = a.gate.w + id*a.gate.expert_w_stride;
    const uint64_t uw = a.up.w + id*a.up.expert_w_stride;
    const uint64_t gs = a.gate.ws + id*a.gate.expert_s_stride;
    const uint64_t us = a.up.ws + id*a.up.expert_s_stride;
#pragma unroll 1
    for (unsigned c = t/32; c < 32; c += 8) {
        unsigned chunk = shared ? 0 : (c & 15u);
        while (chunk >= steps) chunk -= steps;
        float g = 0.f, u = 0.f;
#pragma unroll 1
        for (unsigned i = 0; i < steps; ++i) {
            const unsigned k = 32*chunk + l;
            if (++chunk == steps) chunk = 0;
            if (k >= n) continue;
            const unsigned j = block_mul(b*32+c,n) + k;
            const Cmp4 x = code[k];
            const F2H s = scale[k];
            if (shared) {
                const U4 w = pair_load(a.shared_gate,j), v = pair_load(a.shared_up,j);
                const U4 act{x.x,x.y,x.z,x.w};
                g = fmaf(float(dot8x4_v3(w,act)),vjdsparkv3::half(raw_b16(a.shared_gate_s,2*j))*s.x,g);
                u = fmaf(float(dot8x4_v3(v,act)),vjdsparkv3::half(raw_b16(a.shared_up_s,2*j))*s.x,u);
            } else {
                const unsigned offset = block_mul(j,12);
                const U3 w = raw_b96(gw,offset), v = raw_b96(uw,offset);
                const unsigned dg = raw_b32(gs,4*(j/2)), du = raw_b32(us,4*(j/2));
                g = fmaf(vjdsparkv3::half(dg),s.x*float(q3_dot_u(q3_unpack(w),x))-vjdsparkv3::half(dg>>16)*s.y,g);
                u = fmaf(vjdsparkv3::half(du),s.x*float(q3_dot_u(q3_unpack(v),x))-vjdsparkv3::half(du>>16)*s.y,u);
            }
        }
        g = sum32(g); u = sum32(u);
        if (!l) { gate[c] = g; up[c] = u; }
    }
    __syncthreads();
    if (t < 32) {
        float g = gate[l], u = up[l];
        if (a.limit > 0) {
            g = fminf(g,a.limit);
            u = fmaxf(-a.limit,fminf(u,a.limit));
        }
        quant_v3<true>((g/(1.f+v3_exp(-g)))*u, shared ? b : slot*nb+b, l,
                       shared ? a.sq : a.eq, shared ? a.ss : a.es);
    }
    w4_drain_all();
}

// TP3 inter <= 1024: exactly one K chunk. Stage all three compact tiles
// concurrently, overlap with shared W4, then fold slots in original order.
V4_ENTRY void vj_dspark_v5_down(DraftBatchV3 batch) {
    const auto a = batch.get<DownArgs>(blockIdx.x);
    const unsigned t = threadIdx.x, l = t & 31u, warp = t/32;
    const unsigned nb = a.inter/32, r = blockIdx.y*8 + warp;
    __shared__ Cmp4 code[3][32];
    __shared__ F2H scale[3][32];
    if (warp < 3 && l < nb && at<const unsigned>(a.ids)[warp] < a.experts) {
        const unsigned k = block_mul(warp,nb)+l;
        code[warp][l] = q3_compact(pair_load(a.eq,k));
        scale[warp][l] = ld_f2(a.es,k);
    }
    const unsigned j = block_mul(r,nb)+l;
    float shared = 0.f;
    if (l < nb) {
        const U4 w = pair_load(a.shared_down,j), x = pair_load(a.sq,l);
        const float s = vjdsparkv3::half(raw_b16(a.shared_down_s,2*j));
        shared = fmaf(float(dot8x4_v3(w,x)),s*scale_at_v3(a.ss,l),shared);
    }
    shared = sum32(shared);
    __syncthreads();
    float z = 0.f;
#pragma unroll 1
    for (unsigned slot = 0; slot < 3; ++slot) {
        const unsigned id = at<const unsigned>(a.ids)[slot];
        float p = 0.f;
        if (id < a.experts && l < nb) {
            const U3 w = raw_b96(a.down.w + id*a.down.expert_w_stride,block_mul(j,12));
            const unsigned d = raw_b32(a.down.ws + id*a.down.expert_s_stride,4*(j/2));
            const F2H s = scale[slot][l];
            const int dot = q3_dot_u(q3_unpack(w),code[slot][l]);
            p = fmaf(vjdsparkv3::half(d),s.x*float(dot)-vjdsparkv3::half(d>>16)*s.y,p);
        }
        z = fmaf(at<const float>(a.weights)[slot],sum32(p),z);
    }
    if (!l) at<float>(a.y)[r] = z + shared;
    w4_drain_all();
}
} // namespace vjdsparkv5
