// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_verify_down_v3.hpp"
#include <type_traits>

namespace vjverify::downv3 {
namespace {
using namespace vjverify::dev;
constexpr uint32_t Q3 = kBlocks * 14, W4 = kBlocks * 18;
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

template <bool Shared> struct Weight {
    using Code = std::conditional_t<Shared, uint4, u32x3>;
    Code q;
    uint32_t meta;
};

template <bool Shared>
VJ_V_DEV Weight<Shared> load(__amdgpu_buffer_rsrc_t rs, uint32_t off, uint32_t b) {
    if constexpr (Shared) return {ld_b128<3>(rs, off + b * 16), ld_b16<3>(rs, off + kBlocks * 16 + b * 2)};
    else return {ld_b96<3>(rs, off + b * 12), ld_b32<3>(rs, off + kBlocks * 12 + (b >> 1) * 4)};
}

template <bool Shared>
VJ_V_DEV float accumulate(const Weight<Shared>& w, const Act& x, uint32_t b, float acc) {
    const float sc = h2f(w.meta);
    int32_t dot;
    if constexpr (Shared) dot = dot_q4_bias_lo(w.q, x.q[2 * b]);
    else dot = dot_q3_lo(w.q.x, w.q.z, x.q[2 * b]);
    asm volatile("" : "+v"(dot) :: "memory"); // constrain the two activation-half live ranges
    if constexpr (Shared) dot = dot_q4_bias_hi(w.q, x.q[2 * b + 1], dot);
    else dot = dot_q3_hi(w.q.y, w.q.z, x.q[2 * b + 1], dot);
    const uint2 ss = x.ss[b];
    if constexpr (Shared) return fmaf(sc * __uint_as_float(ss.x), float(dot - 8 * int32_t(ss.y)), acc);
    else return fmaf(sc * __uint_as_float(ss.x), float(dot) - h2f(w.meta >> 16) * float(int32_t(ss.y)), acc);
}

template <uint32_t MaxM, bool Shared, uint32_t Fixed>
VJ_V_DEV void gemv(__amdgpu_buffer_rsrc_t rs, uint32_t off, uint32_t b, uint32_t n,
                   const Act* act, const uint16_t* owners, const float* rw, float* ed) {
    constexpr uint32_t N = Fixed ? Fixed : MaxM;
    if constexpr (Fixed) n = Fixed;
    float acc[N]{};
    auto curr = load<Shared>(rs, off, b);
    auto next = load<Shared>(rs, off, b + 8);
    // Two-deep K pipeline. Builtins leave all waitcnt insertion to LLVM.
    #pragma unroll 1
    for (uint32_t kc = 0; kc < 3; ++kc, b += 8) {
        acc[0] = accumulate(curr, act[0], b, acc[0]);
        if constexpr (Fixed != 1) acc[1] = accumulate(curr, act[1], b, acc[1]);
        if constexpr (!Fixed) {
            acc[2] = accumulate(curr, act[2], b, acc[2]);
            #pragma unroll
            for (uint32_t o = 3; o < N; ++o)
                if (o < n) acc[o] = accumulate(curr, act[o], b, acc[o]);
        }
        curr = next;
        if (kc == 0) next = load<Shared>(rs, off, b + 16);
    }
    // Recompute the slot write coordinates after K rather than carry a
    // separate row address through all the dot products.
    uint32_t t = threadIdx.x;
    asm volatile("" : "+v"(t));
    const uint32_t row = (t >> 3) & (kRows - 1);
    #pragma unroll
    for (uint32_t o = 0; o < N; ++o) {
        if (o >= n) break;
        const float total = sum8(acc[o]);
        if ((t & 7) == 0) {
            const uint16_t own = __builtin_amdgcn_readfirstlane(owners[o]);
            const uint32_t m = token_of(own);
            if constexpr (Shared) ed[(m * kSlots + kRouted) * kRows + row] = total;
            else {
                uint32_t slots = slots_of(own);
                do {
                    const uint32_t s = __builtin_ctz(slots);
                    ed[(m * kSlots + s) * kRows + row] = total * rw[m * kRouted + s];
                    slots &= slots - 1;
                } while (slots);
            }
        }
    }
}

template <uint32_t MaxM, bool Shared>
VJ_V_DEV void dispatch(__amdgpu_buffer_rsrc_t rs, uint32_t off, uint32_t b, uint32_t n,
                       const Act* act, const uint16_t* owners, const float* rw, float* ed) {
    // Select once, outside K. Do not retain all three pipelines' address
    // expressions across this branch (empty compiler-only register ties).
    if (n == 1) {
        asm volatile("" : "+v"(off), "+v"(b));
        gemv<MaxM, Shared, 1>(rs, off, b, n, act, owners, rw, ed);
    } else if (n == 2) {
        asm volatile("" : "+v"(off), "+v"(b));
        gemv<MaxM, Shared, 2>(rs, off, b, n, act, owners, rw, ed);
    } else {
        asm volatile("" : "+v"(off), "+v"(b));
        gemv<MaxM, Shared, 0>(rs, off, b, n, act, owners, rw, ed);
    }
}

template <uint32_t MaxM>
VJ_V_DEV void down(const Args& a) {
    const uint32_t tid = threadIdx.x, M = a.M;
    const auto ix = gptr<const int32_t>(a.idx);
    const auto weights = gptr<const float>(a.w);
    const bool cp = (a.coprune_flags & vjcoprune::kFlagEnabled) != 0;
    const bool am = (a.coprune_flags & vjcoprune::kFlagAcceptMoe) != 0;
    const bool sel = cp || am;
    if (!M || M > MaxM || gridDim.x != kGrid || !a.experts || !a.down_img || !a.sh_down_img ||
        !a.eaq || !a.eas || !a.easum || !a.idx || !a.w || !a.partial ||
        (sel && (!a.coprune_kmin || a.coprune_kmin > kRouted || !(a.coprune_wmin >= 0.0f))) ||
        (am && !a.commit)) {
        if (!tid) vegajet::bar0::sticky_abort(a.status);
        return;
    }

    __shared__ alignas(16) float ed[MaxM * kSlots * kRows];
    static_assert(sizeof(ed) >= sizeof(vjcoprune::Workspace));
    __shared__ Act act[MaxM];
    __shared__ Expert<MaxM> schedule[MaxM * kRouted + 1];
    __shared__ float rw[MaxM * kRouted], s_cp_renorm[MaxM];
    __shared__ uint32_t n_experts;
    __shared__ bool bad;
    const uint32_t np = M * kRouted;
    int32_t id = -1;
    float w = 0.0f;
    if (tid < np) {
        id = ix[tid];
        w = weights[tid];
        if (!sel && w == 0.0f) id = -1;
    }
    if (tid < 64) {
        const auto invalid = __builtin_amdgcn_ballot_w64(id >= 0 && uint32_t(id) >= a.experts);
        if (!tid) bad = invalid != 0;
    }
    __syncthreads();
    if (bad) {
        if (!tid) vegajet::bar0::sticky_abort(a.status);
        return;
    }

    if (sel) {
        auto* ws = reinterpret_cast<vjcoprune::Workspace*>(ed);
        if (tid < np) {
            ws->id[tid] = id;
            ws->w[tid] = id >= 0 && w > 0.0f ? w : 0.0f;
            ws->flags[tid] = id >= 0 ? vjcoprune::kPairActive : 0u;
        }
        if (tid < M) {
            float ss = 0.0f;
            for (uint32_t s = 0; s < kRouted; ++s) {
                const uint32_t p = tid * kRouted + s;
                if (ix[p] >= 0 && weights[p] > 0.0f) ss += weights[p];
            }
            ws->tok_sum[tid] = ss;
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
    #pragma unroll 1
    for (uint32_t u = 0; u <= u_shared; ++u) {
        const uint32_t n = __builtin_amdgcn_readfirstlane(schedule[u].n);
        // Keep staging-only indices out of the weight pipeline's live range.
        uint32_t stage_tid = tid;
        asm volatile("" : "+v"(stage_tid));
        const uint32_t o = (stage_tid >> 5) & 7, b = stage_tid & 31;
        if (o < n && b < kBlocks) {
            const uint32_t ai = activation_slot(schedule[u].own[o]) * kBlocks + b;
            const auto q = gptr<const uint4>(a.eaq) + 2 * ai;
            act[o].q[2 * b] = q[0];
            act[o].q[2 * b + 1] = q[1];
            act[o].ss[b] = {gptr<const uint32_t>(a.eas)[ai], gptr<const uint32_t>(a.easum)[ai]};
        }
        __syncthreads();
        if (u == u_shared) {
            uint32_t t = tid;
            asm volatile("" : "+v"(t));
            const uint32_t row = (t >> 3) & (kRows - 1);
            const auto rs = make_srd(a.sh_down_img + blockIdx.x * kRows * W4);
            dispatch<MaxM, true>(rs, row * W4, t & 7, n, act, schedule[u].own, rw, ed);
        } else {
            uint32_t t = tid;
            asm volatile("" : "+v"(t));
            const uint32_t row = (t >> 3) & (kRows - 1);
            const uint32_t e = __builtin_amdgcn_readfirstlane(schedule[u].id);
            const auto rs = make_srd(a.down_img + uint64_t(e) * a.expert_stride + blockIdx.x * kRows * Q3);
            dispatch<MaxM, false>(rs, row * Q3, t & 7, n, act, schedule[u].own, rw, ed);
        }
        __syncthreads(); // all rows must finish before the next staging overwrite
    }
    for (uint32_t i = tid; i < M * kRows; i += kThreads) {
        const uint32_t m = i / kRows, r = i % kRows;
        const float* e = ed + m * kSlots * kRows + r;
        gptr<float>(a.partial)[m * kDim + blockIdx.x * kRows + r] =
            combine7(e[0], e[kRows], e[2*kRows], e[3*kRows], e[4*kRows], e[5*kRows], e[6*kRows]);
    }
}
template <uint32_t MaxM>
VJ_V_DEV void run(const Args& a) {
    down<MaxM>(a);
    // The following dispatch's AQL fence orders the completed FP32 stores.
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
} // namespace
} // namespace vjverify::downv3

#if VJ_VERIFY_MAXM == 4
extern "C" __global__ __launch_bounds__(256, 3) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_down_gemv_v3_m4(vjverify::downv3::Args a) { vjverify::downv3::run<4>(a); }
#elif VJ_VERIFY_MAXM == 6
extern "C" __global__ __launch_bounds__(256, 3) __attribute__((amdgpu_num_vgpr(48)))
void vj_verify_down_gemv_v3_m6(vjverify::downv3::Args a) { vjverify::downv3::run<6>(a); }
#endif
