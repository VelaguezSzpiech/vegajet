// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_fmv.hiph"
#include "ops/kernels/m5n/vj_m5n_mtp_abi.hpp"

#include "ops/kernels/m5n/vj_m5n_draft_head_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
struct MultiIn {
    const int8_t* q;
    const uint16_t* d;
    const float* enorm;
    const float* hnorm;
    float* x;
    const float* hist[20];
    uint32_t tok[20];
};
struct MultiPick {
    const float* logits;
    uint32_t* ids;
    float* values;
    uint32_t rows;
};
static_assert(sizeof(MultiIn) == 280 && sizeof(MultiPick) == 32);

extern "C" __global__ __launch_bounds__(1024) void batch_front(const MultiIn) {
    const auto* a = (const __attribute__((address_space(4))) MultiIn*)__builtin_amdgcn_kernarg_segment_ptr();
    constexpr uint32_t E = kMixDim / 1024u;
    __shared__ float part[2][16];
    const uint32_t tid = threadIdx.x, t = blockIdx.x;
    const size_t row = size_t(a->tok[t]);
    const float* h = a->hist[t];
    float e[E], p[E], qe = 0.0f, qh = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < E; ++k) {
        const uint32_t i = tid + k * 1024u;
        const uint16_t bits = a->d[row * (kMixDim / 32u) + i / 32u];
        _Float16 d;
        __builtin_memcpy(&d, &bits, 2);
        e[k] = float(a->q[row * kMixDim + i]) * float(d);
        p[k] = h[i];
        qe += e[k] * e[k];
        qh += p[k] * p[k];
    }
    qe = wave_add(qe);
    qh = wave_add(qh);
    if ((tid & 63u) == 0u) part[0][tid >> 6] = qe, part[1][tid >> 6] = qh;
    __syncthreads();
    qe = qh = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 16u; ++w)
        qe += part[0][w], qh += part[1][w];
    const float ke = 1.0f / sqrtf(qe / float(kMixDim) + 1e-5f), kh = 1.0f / sqrtf(qh / float(kMixDim) + 1e-5f);
    float* x = a->x + size_t(t) * 2u * kMixDim;
#pragma unroll
    for (uint32_t k = 0; k < E; ++k) {
        const uint32_t i = tid + k * 1024u;
        x[i] = e[k] * ke * a->enorm[i];
        x[kMixDim + i] = p[k] * kh * a->hnorm[i];
    }
}

__device__ __forceinline__ void wave_best(float& v, uint32_t& id) {
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 64);
        const uint32_t oi = __shfl_xor(id, o, 64);
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }
}

// Two exact scores for each 256-row stripe. The two shard leaders must be among these.
extern "C" __global__ __launch_bounds__(64) void batch_pick(const MultiPick a) {
    const unsigned lane = threadIdx.x, m = blockIdx.y, g = blockIdx.x;
    const unsigned j = g * 256 + lane;
    auto lg = make_srd(a.logits, gridDim.y * a.rows * 4u);
    float best = -INFINITY, second = -INFINITY;
    unsigned first = ~0u, next = ~0u;
#pragma unroll
    for (unsigned u = 0; u < 4; u++) {
        unsigned i = j + 64 * u;
        float z = buf<float>(lg, i * 4, m * a.rows * 4);
        z = i < a.rows ? (isfinite(z) ? z : 3.4e38f) : -INFINITY;
        if (z > best) {
            next = first;
            second = best;
            first = i;
            best = z;
        } else if (z > second) {
            next = i;
            second = z;
        }
    }
    float b = best;
    unsigned id = first;
    wave_best(b, id);
    if (id == first) best = second, first = next;
    wave_best(best, first);
    if (!lane) {
        unsigned dst = m * kDraftCands + g * 2;
        a.ids[dst] = id;
        a.ids[dst + 1] = first;
        a.values[dst] = b;
        a.values[dst + 1] = best;
    }
}
