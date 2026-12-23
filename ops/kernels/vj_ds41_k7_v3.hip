// SPDX-License-Identifier: AGPL-3.0-only
// Raw M=1 K7. Same row images, K-lane accumulation order, and BAR0 wire as K7.
#define VJ_DS41_K7_NO_ENTRIES
#include "ops/kernels/vj_ds41_k7_moe.hip"
#include "ops/kernels/vj_ds41_k7_v3.hpp"
#include "ops/kernels/vj_ds41_k7_v3_math.hpp"
#include "ops/kernels/vj_ds41_q2_moe.hpp"

namespace vjds41k7v3 {
using namespace vegajet::ds41k7;
using namespace vegajet::ds41k7::dev;
namespace bar0 = vegajet::bar0;

static_assert(sizeof(vjds41spec::K7GuFusedArgs) == kGuKernargBytes);
static_assert(sizeof(vjds41spec::K7DownArgs) == kDownKernargBytes);

#define DEV __device__ __forceinline__
#ifdef VJ_DS41_K7_V2_BUILD
constexpr bool kV2 = true;
#else
constexpr bool kV2 = false;
#endif

struct LdsQ8 {
    const uint4* pack;
    DEV uint4 lo(uint32_t b) const { return pack[3u * b]; }
    DEV uint4 hi(uint32_t b) const { return pack[3u * b + 1u]; }
    DEV uint2 meta(uint32_t b) const { return *reinterpret_cast<const uint2*>(pack + 3u * b + 2u); }
};

// Only the current Q8 block is needed by each 8-lane group. Keep the small
// read-only image cacheable and share each half-block across two rows in VGPRs.
struct GlobalQ8 {
    __amdgpu_buffer_rsrc_t codes, scales, sums;
    DEV uint4 lo(uint32_t b) const { return ld_b128<0u>(codes, b * 32u); }
    DEV uint4 hi(uint32_t b) const { return ld_b128<0u>(codes, b * 32u + 16u); }
    DEV uint2 meta(uint32_t b) const { return make_uint2(ld_b32<0u>(scales, b * 4u), ld_b32<0u>(sums, b * 4u)); }
};

#ifdef VJ_DS41_RAW_K7
#include "vj_ds41_raw_k7.hiph"
#endif
#ifdef VJ_Q2_MOE_BUILD
#include "ops/kernels/vj_ds41_k7_q2_moe.hiph"
#endif

template <bool W4, uint32_t Step, typename Activation>
DEV Pair dot_pair(__amdgpu_buffer_rsrc_t ra, __amdgpu_buffer_rsrc_t rb, uint32_t oa, uint32_t ob,
                  uint32_t nblk, uint32_t lane, Activation x) {
#ifdef VJ_Q2_MOE_BUILD
    if constexpr (__is_same(Activation, LdsQ8)) return q2_pair<W4, Step>(ra, rb, oa, ob, lane, x);
#endif
    // A one-stripe lookahead for stream A; GU can also keep B in flight
    // because its activation vectors come from LDS rather than VMEM.
    constexpr bool PrefetchBoth = Step == kKStepGu;
    Pair acc{0.0f, 0.0f};
    uint4 qa{}, qb{};
    if (lane < nblk) {
        qa = ld_b128<3u>(ra, oa + code_offset<W4>(lane));
        if constexpr (PrefetchBoth) qb = ld_b128<3u>(rb, ob + code_offset<W4>(lane));
    }
    constexpr uint32_t delta = code_offset<W4>(Step);
    uint32_t code = code_offset<W4>(lane), meta = meta_offset<W4>(nblk, lane);
#pragma unroll 1
    for (uint32_t b = lane; b < nblk; b += Step, code += delta, meta += 2u * Step) {
        // Issue both wide loads before consuming either. Q3's fourth dword is
        // unused; even at the last block it is within the row's metadata plane.
        const uint4 wa = qa;
        const uint4 wb = PrefetchBoth ? qb : ld_b128<3u>(rb, ob + code);
        if (b + Step < nblk) {
            qa = ld_b128<3u>(ra, oa + code + delta);
            if constexpr (PrefetchBoth) qb = ld_b128<3u>(rb, ob + code + delta);
            if constexpr (kV2 && Step == kKStepGu) {
                // Compiler dependencies only: schedule current A/B and next A/B
                // together, without handwritten loads or wait counters.
                using Reg4 = uint32_t __attribute__((ext_vector_type(4)));
                asm volatile("" :: "v"(__builtin_bit_cast(Reg4, wa)), "v"(__builtin_bit_cast(Reg4, wb)),
                                    "v"(__builtin_bit_cast(Reg4, qa)), "v"(__builtin_bit_cast(Reg4, qb)));
            }
        }
        const uint32_t ma = W4 ? ld_b16<3u>(ra, oa + meta) : ld_b32<3u>(ra, oa + meta);
        const uint32_t mb = W4 ? ld_b16<3u>(rb, ob + meta) : ld_b32<3u>(rb, ob + meta);
        const uint4 xa = x.lo(b);
        if constexpr (!W4) asm volatile("" :: "v"(wa.w), "v"(wb.w));
        int32_t da, db;
        if constexpr (W4) {
            da = dot_q4_bias_lo(wa, xa);
            db = dot_q4_bias_lo(wb, xa);
        } else {
            da = dot_q3_lo(wa.x, wa.z, xa);
            db = dot_q3_lo(wb.x, wb.z, xa);
        }
        asm volatile("" ::: "memory");  // keep the two activation halves from overlapping
        const uint4 xb = x.hi(b);
        if constexpr (W4) {
            da = dot_q4_bias_hi(wa, xb, da);
            db = dot_q4_bias_hi(wb, xb, db);
        } else {
            da = dot_q3_hi(wa.y, wa.z, xb, da);
            db = dot_q3_hi(wb.y, wb.z, xb, db);
        }
        asm volatile("" ::: "memory");
        const uint2 xm = x.meta(b);
        const float xs = __uint_as_float(xm.x);
        const int32_t sum = static_cast<int32_t>(xm.y);
        acc.a = accum_dot<W4>(acc.a, da, ma, xs, sum);
        acc.b = accum_dot<W4>(acc.b, db, mb, xs, sum);
    }
    return acc;
}

template <bool W4>
DEV void gu_rows(uint64_t gate, uint64_t up, uint32_t stride, uint32_t row, uint32_t nblk,
                 uint32_t tid, float limit, const uint4* pack, float* act) {
    const auto ra = make_srd(gate), rb = make_srd(up);
    const uint32_t local = 2u * (tid >> 5), lane = tid & 31u;
    uint32_t off = (row + local) * stride;
#pragma unroll 1
    for (uint32_t i = 0; i < 2; ++i, off += stride) {
#ifdef VJ_DS41_RAW_K7
        const Pair v = burst<W4, kKStepGu>(ra, rb, off, off, 160, lane, LdsQ8{pack});
#else
        const Pair v = dot_pair<W4, kKStepGu>(ra, rb, off, off, nblk, lane, LdsQ8{pack});
#endif
        const float g = sum32(v.a), u = sum32(v.b);
        if (lane == 0) act[local + i] = k7_swiglu(g, u, limit);
    }
}

DEV void gu(const vjds41spec::K7GuFusedArgs& a) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t nblk = a.dim / 32u, nbo = a.inter / 32u;
    // Distribute the larger shared-W4 tiles across the schedule instead of
    // making the final contiguous run of workgroups all shared tiles.
    const uint32_t oblk = kV2 ? blockIdx.x / kSlots : blockIdx.x % nbo;
    const uint32_t slot_idx = blockIdx.x - oblk * kSlots;
    const uint32_t slot = kV2 ? (slot_idx ? slot_idx - 1u : kSlots - 1u) : blockIdx.x / nbo;
    const bool shared = slot == 6u;
    const int32_t eid = shared ? 0 : gptr<const int32_t>(a.idx)[slot];
    const uint32_t oi = slot * nbo + oblk;
    if (eid < 0 || static_cast<uint32_t>(eid) >= a.experts) {
        if (tid < 32u) gptr<int8_t>(a.eaq)[oi * 32u + tid] = 0;
        if (tid == 0u) {
            gptr<float>(a.eas)[oi] = 0.0f;
            gptr<int32_t>(a.easum)[oi] = 0;
            if (eid >= 0) bar0::sticky_abort(a.status);
        }
        return;
    }
    __shared__ __align__(16) uint32_t pack[kMaxRows / 32u * 12u];
    __shared__ float act[32];
#ifdef VJ_DS41_RAW_K7
    stage_gu(a.x, tid, shared, pack);
#else
    for (uint32_t b = tid >> 5; b < nblk; b += kThreads / 32u) {
        const float v = gptr<const float>(a.x)[b * 32u + lane];
        const float mx = max32(fabsf(v));
        const int32_t q = k7_q8_round(v, k7_q8_inv(mx));
        const int32_t s = sum32_i32(q);
        const uint32_t p = shared ? k7_perm_nibble(lane) : k7_perm_stripe(lane);
        reinterpret_cast<int8_t*>(pack)[b * 48u + p] = static_cast<int8_t>(q);
        if (lane == 0u) {
            pack[b * 12u + 8u] = __float_as_uint(k7_q8_scale(mx));
            pack[b * 12u + 9u] = static_cast<uint32_t>(s);
        }
    }
#endif
    __syncthreads();
    const auto* pack4 = reinterpret_cast<const uint4*>(pack);
    if (shared) {
        gu_rows<true>(a.sh_gate_img, a.sh_up_img, a.w4_stride, oblk * 32u, nblk, tid, a.swiglu_limit, pack4, act);
    } else {
        const uint64_t off = static_cast<uint64_t>(eid) * a.expert_stride;
        gu_rows<false>(a.gate_img + off, a.up_img + off, a.q3_stride, oblk * 32u, nblk, tid, a.swiglu_limit, pack4, act);
    }
    __syncthreads();
    if (tid < 32u) {
        const float v = act[lane];
        const float mx = max32(fabsf(v));
        const int32_t q = k7_q8_round(v, k7_q8_inv(mx));
        const int32_t s = sum32_i32(q);
        const uint32_t p = shared ? k7_perm_nibble(lane) : k7_perm_stripe(lane);
        gptr<int8_t>(a.eaq)[oi * 32u + p] = static_cast<int8_t>(q);
        if (lane == 0u) {
            gptr<float>(a.eas)[oi] = k7_q8_scale(mx);
            gptr<int32_t>(a.easum)[oi] = s;
        }
    }
}

struct DownLds {
#ifdef VJ_DS41_K7_V2_BUILD
#ifdef VJ_Q2_MOE_BUILD
    __align__(16) uint32_t pack[kSlots * 24u * 12u];
#else
    __align__(16) uint32_t pack[kSlots * (kV2MaxInter / 32u) * 12u];
#endif
#endif
    float ed[kSlots][kV2 ? kV2MaxTileRows : kMaxTileRows];
    int32_t ids[6];
    float weights[6], post[4], comb[16];
};

DEV void hc_post(const vjds41spec::K7DownArgs& a, const DownLds& sm, uint32_t row, float f) {
    const uint32_t dim = a.ar.rows;
    auto hc = gptr<float>(a.hc) + row;
    const float r0 = ld_nt_f32(hc), r1 = ld_nt_f32(hc + dim);
    const float r2 = ld_nt_f32(hc + 2u * dim), r3 = ld_nt_f32(hc + 3u * dim);
#pragma unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        hc[k * dim] = k7_hc_post_elem(f, r0, r1, r2, r3, sm.post[k], sm.comb[k], sm.comb[4u+k],
                                    sm.comb[8u+k], sm.comb[12u+k]);
    }
}

template <bool W4>
DEV void down_slot(uint64_t img, uint32_t stride, float w, uint32_t start, uint32_t valid,
                   uint32_t nblk, uint32_t lane, GlobalQ8 x, float* ed) {
    const auto rs = make_srd(img);
    const uint32_t klane = lane & (kKStepDown - 1u);
    uint32_t local = row_pair(0u, lane);
    uint32_t off = (start + local) * stride;
#pragma unroll 1
    for (; local < valid; local += kRowsPerWave, off += kRowsPerWave * stride) {
        const Pair v = dot_pair<W4, kKStepDown>(rs, rs, off, off + stride, nblk, klane, x);
        const float va = sum8(v.a), vb = sum8(v.b);
        if (klane == 0u) {
            ed[local] = W4 ? va : va * w;
            ed[local + 1u] = W4 ? vb : vb * w;
        }
    }
}

#ifdef VJ_DS41_K7_V2_BUILD
template <bool W4>
DEV void down_tile(uint64_t img, uint32_t stride, float w, uint32_t start, uint32_t valid,
                   uint32_t nblk, uint32_t lane, uint32_t stripe, LdsQ8 x, float* ed) {
    const uint32_t local = row_pair(stripe, lane);
    if (local >= valid) return;
    const uint32_t off = (start + local) * stride;
    const auto rs = make_srd(img);
    const uint32_t klane = lane & 7u;
#ifdef VJ_Q2_MOE_BUILD
#pragma unroll 1
    for (unsigned j = 0; j < 2; ++j) {
        const float total = q2_down_row<W4>(rs, off + j*stride, klane, x);
        if (!klane) ed[local + j] = W4 ? total : total*w;
    }
#else
    const Pair v = dot_pair<W4, kKStepDown>(rs, rs, off, off + stride, nblk, klane, x);
    const float va = sum8(v.a), vb = sum8(v.b);
    if (!klane) {
        ed[local] = W4 ? va : va * w;
        ed[local + 1u] = W4 ? vb : vb * w;
    }
#endif
}
#endif

template <bool ComputeOnly = false>
DEV void down(const vjds41spec::K7DownArgs& a, DownLds& sm) {
    const auto& ar = a.ar;
    const uint32_t tid = threadIdx.x;
#ifdef VJ_DS41_RAW_K7
    const uint32_t tile = blockIdx.x / 3u;
#else
    const uint32_t tile = blockIdx.x;
#endif
    const uint32_t rows = ar.tile_rows;
    if (!rows || rows > (kV2 ? kV2MaxTileRows : kMaxTileRows) || (rows & 1u) || (ar.rows & 1u) ||
        (kV2 && (!a.inter || a.inter > kV2MaxInter || (a.inter & 63u))) ||
        (!ComputeOnly && !bar0::direct_push_3(ar, 0u, ar.rows))) {
        if (tid == 0) bar0::sticky_abort(a.status);
        return;
    }
    const uint32_t start = tile * rows;
    if (start >= ar.rows) return;
    const uint32_t valid = min(rows, ar.rows - start);
    const uint32_t nblk = a.inter / 32u;
    if (tid < 6u) {
        sm.ids[tid] = gptr<const int32_t>(a.idx)[tid];
        sm.weights[tid] = gptr<const float>(a.w)[tid];
    }
    if (a.hc) {
        if (tid < 4u) sm.post[tid] = ld_nt_f32(gptr<const float>(a.post) + tid);
        if (tid < 16u) sm.comb[tid] = ld_nt_f32(gptr<const float>(a.comb) + tid);
    }
#ifdef VJ_DS41_K7_V2_BUILD
    auto* pack = reinterpret_cast<uint4*>(sm.pack);
#ifdef VJ_Q2_MOE_BUILD
    for (uint32_t j = tid; j < 4u * kSlots * nblk; j += kThreads)
        reinterpret_cast<uint2*>(pack)[6u * (j >> 2u) + (j & 3u)] = gptr<const uint2>(a.eaq)[j];
#else
    for (uint32_t j = tid; j < 2u * kSlots * nblk; j += kThreads) {
        pack[3u * (j >> 1u) + (j & 1u)] = gptr<const uint4>(a.eaq)[j];
    }
#endif
    if (tid < kSlots * nblk) {
        sm.pack[tid * 12u + 8u] = __float_as_uint(gptr<const float>(a.eas)[tid]);
        sm.pack[tid * 12u + 9u] = static_cast<uint32_t>(gptr<const int32_t>(a.easum)[tid]);
    }
    __syncthreads();
    // Round-robin stripes rather than one entire slot per wave. Wave 7
    // participates, and shared/routed work interleave.
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
    const uint32_t units = ((valid + kRowsPerWave - 1u) / kRowsPerWave) * kSlots;
#ifdef VJ_DS41_RAW_K7
    const uint32_t first = (blockIdx.x % 3u) * 2u * kSlots;
    const uint32_t end = min(first + 2u * kSlots, units);
#else
    const uint32_t first = 0, end = units;
#endif
    for (uint32_t unit = first + wave; unit < end; unit += kThreads / 64u) {
        const uint32_t slot = unit % kSlots, stripe = unit / kSlots;
        const LdsQ8 x{pack + 3u * slot * nblk};
        if (slot == 6u) {
            down_tile<true>(a.sh_down_img, a.w4_stride, 1.0f, start, valid, nblk, lane, stripe, x, sm.ed[6]);
        } else {
            const int32_t id = __builtin_amdgcn_readfirstlane(sm.ids[slot]);
            const float w = uniform_f32(sm.weights[slot]);
            if (k7_slot_active(id, w) && static_cast<uint32_t>(id) < a.experts) {
                const uint64_t base = a.down_img + static_cast<uint64_t>(id) * a.expert_stride;
                down_tile<false>(base, a.q3_stride, w, start, valid, nblk, lane, stripe, x, sm.ed[slot]);
            } else {
                if (k7_slot_active(id, w) && lane == 0u) bar0::sticky_abort(a.status);
                const uint32_t row = stripe * kRowsPerWave + lane;
                if (lane < kRowsPerWave && row < valid) sm.ed[slot][row] = 0.0f;
            }
        }
    }
#else
    __syncthreads();

    // A wave owns a whole slot, reusing its descriptors and its cache-hot input
    // across row stripes. Wave 7 joins the collectives but does not compute.
    const uint32_t lane = tid & 63u, slot = __builtin_amdgcn_readfirstlane(tid >> 6);
    if (slot < kSlots) {
        const uint32_t b = slot * nblk;
        const GlobalQ8 x{make_srd(a.eaq + 32ull * b), make_srd(a.eas + 4ull * b), make_srd(a.easum + 4ull * b)};
        if (slot == 6u) {
            down_slot<true>(a.sh_down_img, a.w4_stride, 1.0f, start, valid, nblk, lane, x, sm.ed[6]);
        } else {
            const int32_t id = __builtin_amdgcn_readfirstlane(sm.ids[slot]);
            const float w = uniform_f32(sm.weights[slot]);
            if (k7_slot_active(id, w) && static_cast<uint32_t>(id) < a.experts) {
                const uint64_t base = a.down_img + static_cast<uint64_t>(id) * a.expert_stride;
                down_slot<false>(base, a.q3_stride, w, start, valid, nblk, lane, x, sm.ed[slot]);
            } else {
                if (k7_slot_active(id, w) && lane == 0u) bar0::sticky_abort(a.status);
                for (uint32_t r = lane; r < valid; r += 64u) sm.ed[slot][r] = 0.0f;
            }
        }
    }
#endif
    __syncthreads();

#ifdef VJ_DS41_RAW_K7
    const uint32_t pair = (blockIdx.x % 3u) * 16u + tid;
    if (tid < 16u && pair < valid / 2u) {
        const uint32_t r = pair * 2u;
#else
    if (tid < valid / 2u) {
        const uint32_t r = tid * 2u;
#endif
        const float v0 = k7_combine7(sm.ed[0][r], sm.ed[1][r], sm.ed[2][r], sm.ed[3][r], sm.ed[4][r], sm.ed[5][r], sm.ed[6][r]);
        const uint32_t s = r + 1u;
        const float v1 = k7_combine7(sm.ed[0][s], sm.ed[1][s], sm.ed[2][s], sm.ed[3][s], sm.ed[4][s], sm.ed[5][s], sm.ed[6][s]);
        if constexpr (ComputeOnly) {
            gptr<float>(ar.out)[start + r] = v0;
            gptr<float>(ar.out)[start + r + 1u] = v1;
        } else {
#ifdef VJ_DS41_RAW_K7
            auto partial = gptr<float>(ar.partial + 256) + start + r;
            __builtin_nontemporal_store(v0, partial);
            __builtin_nontemporal_store(v1, partial + 1);
#else
            bar0::push_pair_3(ar, start + r, v0, v1);
#endif
        }
    }
    if constexpr (ComputeOnly) return;
#ifdef VJ_DS41_RAW_K7
    // No grid wait. Last arrival alone owns ALL peer writes and publication.
    bar0::drain_own_stores();
    __syncthreads();
    __shared__ unsigned last;
    if (!tid) {
        auto count = gptr<unsigned>(ar.partial) + tile;
        last = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 2u;
        if (last) __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!last) return;
    if (tid < valid / 2u) {
        const uint32_t r = start + 2u * tid;
        const auto src = gptr<const float>(ar.partial + 256) + r;
        bar0::push_pair_3(ar, r, ld_nt_f32(src), ld_nt_f32(src + 1));
    }
#endif
    if (!bar0::publish_and_wait<true, false>(ar, tile, tid, reinterpret_cast<uint32_t*>(a.status))) return;

    if (tid < valid / 2u) {
        const uint32_t p = (start >> 1) + tid;
        const uint32_t pairs = ar_row_stride(ar) >> 1;
        const auto rx = gptr<const uint32_t>(ar.rx) + static_cast<uint64_t>(ar.epoch & 1u) * ar.n * pairs + p;
        const uint32_t w0 = __builtin_nontemporal_load(rx);
        const uint32_t w1 = __builtin_nontemporal_load(rx + pairs);
        const uint32_t w2 = __builtin_nontemporal_load(rx + 2u * pairs);
        auto out = gptr<float>(ar.out);
#pragma unroll 1
        for (uint32_t e = 0; e < 2; ++e) {
            const float f = k7_wire_reduce3(w0, w1, w2, e);
            const uint32_t r = p * 2u + e;
            out[r] = f;
            if (a.hc) hc_post(a, sm, r, f);
        }
    }
}
#undef DEV
}  // namespace vjds41k7v3

#ifdef VJ_DS41_RAW_K7
extern "C" __global__ __launch_bounds__(512, 6)
void vj_ds41_raw_down_compute(const vjds41spec::K7DownArgs a) {
    __shared__ vjds41k7v3::DownLds sm;
    vjds41k7v3::down<true>(a, sm);
    vegajet::bar0::drain_own_stores();
}
#endif
#ifdef VJ_Q2_MOE_BUILD
extern "C" __global__ __launch_bounds__(512, 3) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_k7_gu_q2(const vjds41spec::K7GuFusedArgs a) {
    if (gridDim.x == 7*24 && blockDim.x == 512 && gridDim.y == 1 && gridDim.z == 1 &&
        blockDim.y == 1 && blockDim.z == 1 && a.dim == 5120 && a.inter == 768 &&
        a.q3_stride == 1600 && a.w4_stride == 2880 && a.expert_stride == 768ull*1600)
        vjds41k7v3::gu(a);
    else if (!threadIdx.x) vegajet::bar0::sticky_abort(a.status);
    vegajet::bar0::drain_own_stores();
}
#define VJ_Q2_DOWN(name, compute_only) \
extern "C" __global__ __launch_bounds__(512, 3) __attribute__((amdgpu_num_vgpr(40))) \
void name(const vjds41spec::K7DownArgs a) { \
    __shared__ vjds41k7v3::DownLds sm; \
    if (gridDim.x == 60 && blockDim.x == 512 && gridDim.y == 1 && gridDim.z == 1 && \
        blockDim.y == 1 && blockDim.z == 1 && a.inter == 768 && a.q3_stride == 240 && \
        a.w4_stride == 432 && a.expert_stride == 5120ull*240 && a.ar.rows == 5120 && a.ar.tile_rows == 86) \
        vjds41k7v3::down<compute_only>(a, sm); \
    else if (!threadIdx.x) vegajet::bar0::sticky_abort(a.status); \
    vegajet::bar0::drain_own_stores(); \
}
VJ_Q2_DOWN(vj_ds41_k7_down_q2, false)
VJ_Q2_DOWN(vj_ds41_k7_down_q2_compute, true)
#undef VJ_Q2_DOWN
#endif
#ifdef VJ_DS41_K7_BENCH_BUILD
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_k7_down_compute(const vjds41spec::K7DownArgs a) {
    __shared__ vegajet::ds41k7::dev::K7DownSmem sm;
    (void)vegajet::ds41k7::dev::down_body_impl<false, true>(a, sm);
    vegajet::bar0::drain_own_stores();
}
extern "C" __global__ __launch_bounds__(vjds41k7v3::kThreads, 6)
void vj_ds41_k7_down_v2_compute(const vjds41spec::K7DownArgs a) {
    __shared__ vjds41k7v3::DownLds sm;
    vjds41k7v3::down<true>(a, sm);
    vegajet::bar0::drain_own_stores();
}
#else
#ifdef VJ_DS41_RAW_K7
#define VJ_K7_GU_ENTRY vj_ds41_raw_gu
#define VJ_K7_DOWN_ENTRY vj_ds41_raw_down
#elif defined(VJ_DS41_K7_V2_BUILD)
#define VJ_K7_GU_ENTRY vj_ds41_k7_gu_v2
#define VJ_K7_DOWN_ENTRY vj_ds41_k7_down_v2
#else
#define VJ_K7_GU_ENTRY vj_ds41_k7_gu_v3
#define VJ_K7_DOWN_ENTRY vj_ds41_k7_down_v3
#endif
extern "C" __global__ __launch_bounds__(vjds41k7v3::kThreads, 6)
void VJ_K7_GU_ENTRY(const vjds41spec::K7GuFusedArgs a) {
    vjds41k7v3::gu(a);
    vegajet::bar0::drain_own_stores();
}

extern "C" __global__ __launch_bounds__(vjds41k7v3::kThreads, 6)
void VJ_K7_DOWN_ENTRY(const vjds41spec::K7DownArgs a) {
    __shared__ vjds41k7v3::DownLds sm;
    vjds41k7v3::down(a, sm);
    vegajet::bar0::drain_own_stores();
}
#endif
