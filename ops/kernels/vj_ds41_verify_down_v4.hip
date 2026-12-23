// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_q2_moe.hpp"

namespace vjverify::downv4 {
namespace {
using namespace vjverify::dev;
using namespace vjverify::downv3;
#ifdef VJ_Q2_MOE_BUILD
constexpr bool kQ2 = true;
#else
constexpr bool kQ2 = false;
#endif
constexpr uint32_t kCode = kQ2 ? 8 : 12;
constexpr uint32_t Routed = kBlocks * (kCode + 2), W4 = kBlocks * 18;
static_assert(kDim == kVerifyDim && kRouted == kVerifyRouted && kBlocks == kVerifyDownBlocks);

struct Act {
    // GU emits signed INT8, not packed INT4: 24*(32+4+4) = 960 B/owner.
    uint4 q[2 * kBlocks];
    uint2 ss[kBlocks]; // bit-cast FP32 scale, signed sum
};
static_assert(sizeof(Act) == 960);

template <uint32_t MaxM> struct Expert {
    int32_t id;
    uint32_t n;
    uint16_t own[MaxM];
};

struct Weight { uint4 q; uint32_t meta; };

template <bool Shared, uint32_t K>
VJ_V_DEV Weight load(__amdgpu_buffer_rsrc_t rs, uint32_t code, uint32_t meta) {
    // Q3 consumes xyz only. The fourth dword overlaps the next block (or the
    // first metadata word for block 23), always inside this same row image.
    if constexpr (Shared) return {ld_b128<2>(rs, code + K * 16), ld_b16<2>(rs, meta + K * 2)};
    else return {ld_b128<2>(rs, code + K * kCode), ld_b32<2>(rs, meta + K * 2)};
}

template <bool Shared>
VJ_V_DEV float accumulate(const Weight& w, const Act& x, uint32_t b, float acc) {
    auto q = w.q;
    auto meta = w.meta;
    // Keep packed weights live across owners, not 24 unpacked stripes and
    // six FP32 metadata values hoisted by LICM. No hardware instruction.
    if constexpr (!Shared) asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(meta));
    else asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w), "+v"(meta));
    const float sc = h2f(meta);
    int32_t dot;
    if constexpr (Shared) dot = dot_q4_bias_lo(q, x.q[2 * b]);
    else if constexpr (kQ2) dot = vjq2moe::half_dot(q.x, x.q[2 * b]);
    else dot = dot_q3_lo(q.x, q.z, x.q[2 * b]);
    asm volatile("" : "+v"(dot) :: "memory"); // constrain the two activation-half live ranges
    if constexpr (Shared) dot = dot_q4_bias_hi(q, x.q[2 * b + 1], dot);
    else if constexpr (kQ2) dot = vjq2moe::half_dot(q.y, x.q[2 * b + 1], dot);
    else dot = dot_q3_hi(q.y, q.z, x.q[2 * b + 1], dot);
    const uint2 ss = x.ss[b];
    if constexpr (Shared) return fmaf(sc * __uint_as_float(ss.x), float(dot - 8 * int32_t(ss.y)), acc);
    else return fmaf(sc * __uint_as_float(ss.x), float(dot) - h2f(meta >> 16) * float(int32_t(ss.y)), acc);
}

template <bool Shared>
VJ_V_DEV void gemv(__amdgpu_buffer_rsrc_t rs, uint32_t off, uint32_t b, uint32_t n,
                   const Act* act, const uint16_t* owners, const float* rw, float* ed) {
    const uint32_t code = off + (Shared ? b * 16 : b * kCode);
    const uint32_t meta = off + (Shared ? kBlocks * 16 + b * 2 : kBlocks * kCode + (b & ~1u) * 2);
    const auto w0 = load<Shared, 0>(rs, code, meta);
    const auto w1 = load<Shared, 8>(rs, code, meta);
    const auto w2 = load<Shared, 16>(rs, code, meta);
    __builtin_amdgcn_sched_barrier(0);
    // Keep x4 for the overlapping Q3 reads and force one drain for the
    // triplet. Empty compiler operands only; LLVM owns the VMEM wait.
    asm volatile("" :: "v"(w0.q.w), "v"(w1.q.w), "v"(w2.q.w),
                       "v"(w0.meta), "v"(w1.meta), "v"(w2.meta) : "memory");
    // Reuse the prefetched triplet for all owners; only one FP32 accumulator
    // is live. Keep the original three per-lane FMA steps and xor tree.
    #pragma unroll 1
    for (uint32_t o = 0; o < n; ++o) {
        const Act& x = act[o];
        float acc = accumulate<Shared>(w0, x, b, 0.0f);
        acc = accumulate<Shared>(w1, x, b + 8, acc);
        acc = accumulate<Shared>(w2, x, b + 16, acc);
        const float total = sum8(acc);
        uint32_t t = threadIdx.x;
        asm volatile("" : "+v"(t)); // reconstruct the row address after the dots
        const uint32_t row = (t >> 3) & (kRows - 1);
        if ((t & 7) == 0) {
            if constexpr (Shared) ed[(o * kSlots + kRouted) * kRows + row] = total;
            else {
                const uint32_t own = __builtin_amdgcn_readfirstlane(owners[o]);
                const uint32_t m = token_of(own);
                uint32_t slots = slots_of(own);
                do {
                    const uint32_t s = __builtin_ctz(slots);
                    const float route = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(rw[m * kRouted + s])));
                    ed[(m * kSlots + s) * kRows + row] = total * route;
                    slots &= slots - 1;
                } while (slots);
            }
        }
    }
}

template <uint32_t MaxM>
VJ_V_DEV bool down(const Args& a) {
    const uint32_t tid = threadIdx.x, M = a.M;
    const auto ix = gptr<const int32_t>(a.idx);
    const auto weights = gptr<const float>(a.w);
    const bool cp = (a.coprune_flags & vjcoprune::kFlagEnabled) != 0;
    const bool am = (a.coprune_flags & vjcoprune::kFlagAcceptMoe) != 0;
    const bool sel = cp || am;
    if (!M || M > MaxM || gridDim.x != kGrid || !a.experts || !a.down_img || !a.sh_down_img ||
        !a.eaq || !a.eas || !a.easum || !a.idx || !a.w || !a.partial ||
        (sel && (!a.coprune_kmin || a.coprune_kmin > kRouted || !(a.coprune_wmin >= 0.0f))) ||
        (am && !a.commit)) return false;

    __shared__ alignas(16) float ed[MaxM * kSlots * kRows];
    static_assert(sizeof(ed) >= sizeof(vjcoprune::Workspace));
    __shared__ Act phase[MaxM + 4];
    __shared__ Expert<MaxM> schedule[MaxM * kRouted + 1];
    __shared__ float rw[MaxM * kRouted], s_cp_renorm[MaxM];
    __shared__ uint32_t n_experts;
    __shared__ bool bad;
    const uint32_t np = M * kRouted;
    int32_t id = -1;
    float w = 0.0f;
    if (tid < 64) {
        if (tid < np) {
            if constexpr (kQ2) {
                // Four adjacent lanes share a route vector. Slide the final
                // window back for odd M so it never crosses the allocation.
                const unsigned base = min(tid & ~3u, np - 4u);
                const auto pick = [&](uint4 v) {
                    const unsigned j = tid - base;
                    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
                };
                const auto iv = ld_b128<0>(make_srd(a.idx), base*4);
                const auto wv = ld_b128<0>(make_srd(a.w), base*4);
                __builtin_amdgcn_sched_barrier(0);
                id = int(pick(iv));
                w = __uint_as_float(pick(wv));
            } else {
                id = ix[tid];
                w = weights[tid];
            }
        }
        const auto invalid = __builtin_amdgcn_ballot_w64(invalid_expert(id, w, sel, a.experts));
        if (!tid) bad = invalid != 0;
    }
    __syncthreads();
    if (bad) return false;

    if (sel) {
        auto* ws = reinterpret_cast<vjcoprune::Workspace*>(ed);
        const float pos = id >= 0 && w > 0.0f ? w : 0.0f;
        if (tid < np) {
            ws->id[tid] = id;
            ws->w[tid] = pos;
            ws->flags[tid] = id >= 0 ? vjcoprune::kPairActive : 0u;
        }
        if (tid < 64) {
            // Gather the six original slot weights in order from wave 0;
            // only consumers 0..M-1 use the sum, but all source lanes execute.
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t s = 0; s < kRouted; ++s)
                ss += __shfl(pos, (tid * kRouted + s) & 63, 64);
            if (tid < M) ws->tok_sum[tid] = ss;
        }
        __syncthreads();
        if (am)
            vjcoprune::device_select_acceptmoe_ws(ws, M, kRouted, a.coprune_kmin,
                                                  a.coprune_wmin, a.commit, s_cp_renorm);
        else
            vjcoprune::device_select_ws(ws, M, kRouted, a.coprune_kmin, a.coprune_max_unique,
                                        a.coprune_wmin, s_cp_renorm);
        if (tid < np) {
            if (!(ws->flags[tid] & vjcoprune::kPairAdmitted)) id = -1;
            w *= s_cp_renorm[tid / kRouted];
        }
        __syncthreads(); // release the overlay before writing ed
    }
    if (!sel && w == 0.0f) id = -1;
    if (tid < np) rw[tid] = w;
    if (tid < 64) {
        uint64_t remaining = __builtin_amdgcn_ballot_w64(id >= 0);
        uint32_t u = 0;
        while (remaining) {
            const auto expert = __builtin_amdgcn_readlane(id, __builtin_ctzll(remaining));
            const uint64_t pairs = __builtin_amdgcn_ballot_w64(id == expert);
            if (tid < M) {
                const uint32_t n = compact(pairs, tid, schedule[u].own);
                if (!tid) { schedule[u].id = expert; schedule[u].n = n; }
            }
            remaining &= ~pairs;
            ++u;
        }
        if (tid < M) schedule[u].own[tid] = owner(tid, 1u << kRouted);
        if (!tid) { schedule[u].n = M; n_experts = u; }
    }
    for (uint32_t i = tid; i < M * kSlots * kRows; i += kThreads) ed[i] = 0.0f;
    __syncthreads();

    const uint32_t u_shared = __builtin_amdgcn_readfirstlane(n_experts);
    const auto xq = make_srd(a.eaq), xs = make_srd(a.eas), xsum = make_srd(a.easum);
    uint32_t prev = 1; // first staging writes bank 0, with no readers to retire
    #pragma unroll 1
    for (uint32_t u = 0; u <= u_shared; ++u) {
        const uint32_t n = __builtin_amdgcn_readfirstlane(schedule[u].n);
        const uint32_t bank = MaxM == 4 ? prev ^ 1u : next_bank(prev, n);
        // Same-bank fallback only for consecutive large owner groups (M6).
        if constexpr (MaxM > 4) {
            if (bank == prev) __syncthreads();
        }
        prev = bank;
        Act* act = phase + bank * MaxM;
        // Keep staging-only indices out of the weight pipeline's live range.
        uint32_t stage_tid = tid;
        asm volatile("" : "+v"(stage_tid));
        const uint32_t o = stage_tid >> 3, b = stage_tid & 7;
        if (o < n) {
            const uint32_t ai = activation_slot(schedule[u].own[o]) * kBlocks + b;
            uint4 lo[3], hi[3];
            uint2 ss[3];
            // Gather scale/sum in the same VMEM burst as the codes. Each
            // vector services four consecutive blocks; the final two lanes
            // reuse the last valid address and do not publish duplicates.
            uint4 sc{}, su{};
            if constexpr (kQ2) {
                const unsigned group = (ai - b) + 4*min(b, 5u);
                sc = ld_b128<0>(xs, group*4);
                su = ld_b128<0>(xsum, group*4);
            }
            // Eight lanes per owner issue the same three stripes as the GEMV.
            // The six cached vectors cover all 32 activation bytes per block.
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k) {
                lo[k] = ld_b128<0>(xq, ai * 32 + k * 256);
                hi[k] = ld_b128<0>(xq, ai * 32 + k * 256 + 16);
                if constexpr (!kQ2) ss[k] = {ld_b32<0>(xs, ai * 4 + k * 32), ld_b32<0>(xsum, ai * 4 + k * 32)};
            }
            __builtin_amdgcn_sched_barrier(0);
            uint32_t owner_off;
            asm("v_mul_u32_u24 %0, 960, %1" : "=v"(owner_off) : "v"(o));
            auto& dst = *reinterpret_cast<Act*>(reinterpret_cast<char*>(act) + owner_off);
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k) {
                dst.q[2 * (b + 8*k)] = lo[k];
                dst.q[2 * (b + 8*k) + 1] = hi[k];
                if constexpr (!kQ2) dst.ss[b + 8*k] = ss[k];
            }
            // Consume both vector results before diverging, so the whole
            // wave finishes its one VMEM burst before the LDS barrier.
            if constexpr (kQ2) asm volatile("" :: "v"(sc.w), "v"(su.w) : "memory");
            if constexpr (kQ2) if (b < 6) {
                auto* p = dst.ss + 4*b;
                p[0] = {sc.x, su.x}; p[1] = {sc.y, su.y};
                p[2] = {sc.z, su.z}; p[3] = {sc.w, su.w};
            }
        }
        __syncthreads();
        if (u == u_shared) {
            uint32_t t = tid;
            asm volatile("" : "+v"(t));
            const uint32_t row = (t >> 3) & (kRows - 1);
            const auto rs = make_srd(a.sh_down_img + blockIdx.x * kRows * W4);
            gemv<true>(rs, row * W4, t & 7, n, act, schedule[u].own, rw, ed);
        } else {
            uint32_t t = tid;
            asm volatile("" : "+v"(t));
            const uint32_t row = (t >> 3) & (kRows - 1);
            const uint32_t e = __builtin_amdgcn_readfirstlane(schedule[u].id);
            const auto rs = make_srd(a.down_img + uint64_t(e) * a.expert_stride + blockIdx.x * kRows * Routed);
            gemv<false>(rs, row * Routed, t & 7, n, act, schedule[u].own, rw, ed);
        }
    }
    __syncthreads(); // publish the last expert before combine7
    for (uint32_t i = tid; i < M * kRows; i += kThreads) {
        const uint32_t m = i / kRows, r = i % kRows;
        const float* e = ed + m * kSlots * kRows + r;
        gptr<float>(a.partial)[m * kDim + blockIdx.x * kRows + r] =
            combine7(e[0], e[kRows], e[2*kRows], e[3*kRows], e[4*kRows], e[5*kRows], e[6*kRows]);
    }
    return true;
}
template <uint32_t MaxM>
VJ_V_DEV void run(const Args& a) {
    // Same non-temporal sticky status store as sticky_abort(). The common
    // terminal drain below covers it and the success path's FP32 stores.
    if (!down<MaxM>(a) && threadIdx.x == 0 && a.status)
        vegajet::bar0::store_nt4(a.status, 2u);
    // The following dispatch's AQL fence orders the completed stores.
    if constexpr (kQ2) vegajet::bar0::drain_own_stores();
    else asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
} // namespace
} // namespace vjverify::downv4

#ifdef VJ_Q2_MOE_BUILD
#define vj_verify_down_gemv_v4_m4 vj_verify_down_m4_q2
#define vj_verify_down_gemv_v4_m6 vj_verify_down_m6_q2
#endif
#if VJ_VERIFY_MAXM == 4
extern "C" __global__ __launch_bounds__(256, 3) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_down_gemv_v4_m4(vjverify::downv4::Args a) { vjverify::downv4::run<4>(a); }
#elif VJ_VERIFY_MAXM == 6
extern "C" __global__ __launch_bounds__(256, 3) __attribute__((amdgpu_num_vgpr(48)))
void vj_verify_down_gemv_v4_m6(vjverify::downv4::Args a) { vjverify::downv4::run<6>(a); }
#endif
