// SPDX-License-Identifier: AGPL-3.0-only
// Entry points of the gated DeltaProduct mixer; helpers and the one-token step: vj_m5n_gdp_body.hiph.
#include "vj_m5n_gdp_body.hiph"

VJ_GDP_KERNEL void vj_m5n_gdp_step4(const vegajet::m5n::GdpKA a) { vjm5ngdp::step4_wg(a, blockIdx.x, blockIdx.y); }

VJ_GDP_KERNEL void vj_m5n_gdp_step(const vegajet::m5n::GdpKA a) {
    using namespace vjm5ngdp;
    VJ_GDP_SHARED float y[kConv];
    VJ_GDP_SHARED float ab[4];
    VJ_GDP_SHARED float scratch[8];
    VJ_GDP_SHARED float gs[16];
    const uint32_t h = blockIdx.x, tid = threadIdx.x;
    const uint32_t ch = a.nh * kConv;
    float* ring = reinterpret_cast<float*>(a.conv_ring);
    float s[32];
    load_state(a, h, s, (threadIdx.x >> 2) * 128u + (threadIdx.x & 3u) * 32u);
    for (uint32_t t = 0; t < a.m; ++t) {
        // Opaque per token: otherwise every thread-dependent address is hoisted out of the loop and spills.
        uint32_t tv = tid;
        VJ_GDP_SCHED_FENCE(tv);
        const uint32_t pos = a.pos + t;
        const float* u = reinterpret_cast<const float*>(a.proj) + uint64_t(t) * a.proj_stride;
        // A channel is owned by one thread for all tokens, so its ring write is seen by its later reads.
        const float z = gate_z(a, tv, h, t);
        const float onorm = reinterpret_cast<const float*>(a.o_norm)[h * 64u + (tv >> 2)];
        conv_token(a, tv, h, u, y, [&](uint32_t d, uint32_t c) {
            return pos >= d ? ring[uint64_t((pos - d) & 7u) * ch + c] : 0.0f;
        });
        for (uint32_t i = tv; i < kConv; i += 256u) {
            const uint32_t c = channel(a.nh, h, i);
            ring[uint64_t(pos & 7u) * ch + c] = u[c];
        }
        gate_logits(a, tv, h, reinterpret_cast<const float*>(a.x) + uint64_t(t) * a.x_stride, ab, gs);
        __syncthreads();
        l2_norm(tv, y, scratch);
        __syncthreads();
        const float o = recur(s, y, decay_of(a, h, ab[0]), sigm(ab[1]), sigm(ab[2]), sigm(ab[3]), tv >> 2,
                              (tv & 3u) * 32u);
        store_state(a, (tv >> 2) * 128u + (tv & 3u) * 32u, h, pos + 1u, s);
        gate_norm(a, tv, h, t, o, z, onorm, scratch);
    }
}

VJ_GDP_KERNEL void vj_m5n_gdp_prep(const vegajet::m5n::GdpKA a) {
    using namespace vjm5ngdp;
    VJ_GDP_SHARED float y[kConv];
    VJ_GDP_SHARED float ab[4];
    VJ_GDP_SHARED float scratch[8];
    VJ_GDP_SHARED float gs[16];
    const uint32_t h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const uint32_t ch = a.nh * kConv, pos = a.pos + t;
    const float* proj = reinterpret_cast<const float*>(a.proj);
    const float* ring = reinterpret_cast<const float*>(a.conv_ring);
    // History: tokens of this chunk come from proj, older ones from the ring (read only here; finish writes it).
    conv_token(a, tid, h, proj + uint64_t(t) * a.proj_stride, y, [&](uint32_t d, uint32_t c) {
        if (t >= d) return proj[uint64_t(t - d) * a.proj_stride + c];
        return pos >= d ? ring[uint64_t((pos - d) & 7u) * ch + c] : 0.0f;
    });
    gate_logits(a, tid, h, reinterpret_cast<const float*>(a.x) + uint64_t(t) * a.x_stride, ab, gs);
    __syncthreads();
    l2_norm(tid, y, scratch);
    __syncthreads();
    float* rec = reinterpret_cast<float*>(a.rec) + (uint64_t(t) * a.nh + h) * kGdpRecElems;
    for (uint32_t i = tid; i < kConv; i += 256u) rec[i] = y[i];
    if (tid == 0u) rec[704] = decay_of(a, h, ab[0]);
    if (tid >= 1u && tid < 4u) rec[704u + tid] = sigm(ab[tid]);
}

VJ_GDP_KERNEL void vj_m5n_gdp_recur(const vegajet::m5n::GdpKA a) {
    using namespace vjm5ngdp;
    VJ_GDP_SHARED float tile[kTile * kGdpRecElems];
    const uint32_t h = blockIdx.x, tid = threadIdx.x, r = tid >> 2, c0 = (tid & 3u) * 32u;
    float s[32];
    load_state(a, h, s, (threadIdx.x >> 2) * 128u + (threadIdx.x & 3u) * 32u);
    const float4* rec = reinterpret_cast<const float4*>(a.rec);
    float4* lds = reinterpret_cast<float4*>(tile);
    constexpr uint32_t kRec4 = kGdpRecElems / 4u;
    for (uint32_t base = 0; base < a.m; base += kTile) {
        const uint32_t n = a.m - base < kTile ? a.m - base : kTile;
        __syncthreads();
        for (uint32_t i = tid; i < n * kRec4; i += 256u)
            lds[i] = rec[(uint64_t(base + i / kRec4) * a.nh + h) * kRec4 + i % kRec4];
        __syncthreads();
        for (uint32_t t = 0; t < n; ++t) {
            const float* rc = tile + t * kGdpRecElems;
            const float o = recur(s, rc, rc[704], rc[705], rc[706], rc[707], r, c0);
            if ((tid & 3u) == 0u)
                reinterpret_cast<float*>(a.out)[uint64_t(base + t) * a.out_stride + h * 64u + r] = o;
            // short calls (speculative verify) keep a restorable state after every token, like the step kernel
            if (a.m <= vegajet::m5n::kGdpStepMaxM) store_state(a, (tid >> 2) * 128u + (tid & 3u) * 32u, h, a.pos + base + t + 1u, s);
        }
    }
    if (a.m > vegajet::m5n::kGdpStepMaxM) store_state(a, (tid >> 2) * 128u + (tid & 3u) * 32u, h, a.pos + a.m, s);
}

VJ_GDP_KERNEL void vj_m5n_gdp_finish(const vegajet::m5n::GdpKA a) {
    using namespace vjm5ngdp;
    VJ_GDP_SHARED float rn[4];
    const uint32_t h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float o = reinterpret_cast<const float*>(a.out)[uint64_t(t) * a.out_stride + h * 64u + (tid >> 2)];
    // All four lanes of a quad read row r before lane 0 overwrites it in gate_norm.
    __syncthreads();
    gate_norm(a, tid, h, t, o, gate_z(a, tid, h, t),
              reinterpret_cast<const float*>(a.o_norm)[h * 64u + (tid >> 2)], rn);
    if (t + 8u >= a.m) {  // the last 8 tokens own distinct ring slots
        const uint32_t ch = a.nh * kConv;
        const float* u = reinterpret_cast<const float*>(a.proj) + uint64_t(t) * a.proj_stride;
        float* ring = reinterpret_cast<float*>(a.conv_ring) + uint64_t((a.pos + t) & 7u) * ch;
        for (uint32_t i = tid; i < kConv; i += 256u) {
            const uint32_t c = channel(a.nh, h, i);
            ring[c] = u[c];
        }
    }
}
