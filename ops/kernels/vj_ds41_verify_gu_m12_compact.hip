// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#define VJ_VERIFY_MAXM 12
#include "vj_ds41_verify_gu_prep.hiph"
#include "vj_ds41_verify_m12.hpp"
#ifdef VJ_VERIFY_PMC
#include "vj_ds41_verify_pmc_routes.hiph"
#define vj_verify_gu_prep_m12_compact vj_verify_pmc_prep12
#define vj_verify_gu_m12_compact vj_verify_pmc_gu12
#endif

namespace vjburst {
using namespace vjverify;
using namespace vjverify::dev;
using v3::GuArgs;
constexpr unsigned blocks = v3::kGuBlocks;
static_assert(sizeof(Scratch) < 7 * 7 * kVerifyDim * sizeof(float));

#ifdef VJ_VERIFY_PMC
// Tile-local indices only (at most 1920 blocks, 2880 bytes per row).
VJ_V_DEV unsigned tile_mul(unsigned i, unsigned stride) {
    unsigned offset;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(offset) : "v"(i), "s"(stride));
    return offset;
}
#endif
VJ_V_DEV bool valid(const GuArgs& a) {
    return v3::gu_valid<false>(a) && a.gu.M > 6 && !a.gu.coprune_flags &&
        a.gu.expert_stride >= uint64_t(a.gu.q3_stride) * kVerifyInter && blockDim.x == 256 &&
        gridDim.y == 1 && gridDim.z == 1 && blockDim.y == 1 && blockDim.z == 1;
}
VJ_V_DEV void prepare(const GuArgs& a) {
    const auto& g = a.gu;
    const unsigned tid = threadIdx.x;
    auto s = gptr<Scratch>(a.scratch);
    if (!valid(a) || gridDim.x != v3::gu_prep_grid(g.M)) {
        if (!tid && !blockIdx.x) {
            if (a.scratch) s->count = 0;
            v3::mark_status_sticky(g.status);
        }
        return;
    }
    if (!blockIdx.x) {
        __shared__ int ids[pairs];
        __shared__ Group tmp[pairs + 1];
        const unsigned np = g.M * routed;
        if (tid < np) {
            int id = gptr<const int>(g.idx)[tid];
            if (id >= 0 && unsigned(id) >= g.experts) { v3::mark_status_sticky(g.status); id = -1; }
            ids[tid] = id;
        }
        __syncthreads();
#ifdef VJ_VERIFY_PMC
        __shared__ unsigned order[pairs + 1];
        vjpmc::classify(ids, np, tmp, order);
        if (tid <= np && tmp[tid].owners) {
            const unsigned pos = order[tid] + 1;
#else
        if (tid <= np) collect(ids, np, tid, tmp[tid]);
        __syncthreads();
        if (tid <= np && tmp[tid].owners) {
            const unsigned pos = rank(tmp, np, tid);
#endif
            if (tid == np) s->count = pos;
            auto& dst = s->groups[tid == np ? 0 : pos];
            dst.expert = tmp[tid].expert;
            dst.owners = tmp[tid].owners;
            for (unsigned m = 0; m < g.M; ++m) dst.masks[m] = tmp[tid].masks[m];
        }
        return;
    }
    unsigned xb = (blockIdx.x - 1) * 8 + tid / 32, lane = tid % 32, xi = xb * 32 + lane;
    int code, sum;
    float scale;
    if (g.flags & kVerifyGuInputFp32) {
        const float v = gptr<const float>(g.xq)[xi], mx = max32(fabsf(v));
        code = q8_round(v, q8_inv(mx));
        scale = q8_scale(mx);
        sum = sum32_i32(code);
    } else {
        code = gptr<const int8_t>(g.xq)[xi];
        scale = gptr<const float>(g.xs)[xb];
        sum = gptr<const int>(g.xsum)[xb];
    }
#ifdef VJ_VERIFY_PMC
    // Each 256-thread group covers eight blocks of a single token.
    constexpr unsigned per_token = blocks / 8;
    const unsigned group = blockIdx.x - 1;
    const unsigned m = group / per_token, b = (group % per_token) * 8 + tid / 32;
    auto& x = s->x[0][m][b];
    auto& y = s->x[1][m][b];
#else
    auto& x = s->x[0][xb / blocks][xb % blocks];
    auto& y = s->x[1][xb / blocks][xb % blocks];
#endif
    x.q[perm_stripe(lane)] = y.q[perm_nibble(lane)] = code;
    if (!lane) { x.scale = y.scale = scale; x.sum = y.sum = sum; }
}

struct Tile {
#ifdef VJ_VERIFY_PMC
    uint4 lo[8][32], hi[8][32];
    uint2 ss[8][32];
#else
    uint4 lo[6][32], hi[6][32];
    uint2 ss[6][32];
#endif
    float y[2][width][32];
};
static_assert(sizeof(Tile) <= 16099);
// Reconstruct thread offsets at the point of use; do not keep address
// vectors alive across both projections and all five K stripes.
VJ_V_DEV unsigned tid_now() {
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}
#ifdef VJ_VERIFY_PMC
#include "vj_ds41_verify_pmc_gu12.hiph"
#else
// Gate and up stream independently to keep twelve accumulators live, not
// twenty-four. Each lane retains its weight across both six-token stages.
template<bool Shared>
VJ_V_DEV void project(const GuArgs& a, unsigned e, unsigned own, unsigned ob, Tile& x) {
    constexpr unsigned bytes = Shared ? 16 : 12;
    const auto& g = a.gu;
    const auto src = make_srd(a.scratch + offsetof(Scratch, x) + (Shared ? sizeof(Scratch::x[0]) : 0));
#pragma nounroll
    for (unsigned p = 0; p < 2; ++p) {
        const auto w = make_srd(Shared ? (p ? g.sh_up_img : g.sh_gate_img) :
                               (p ? g.up_img : g.gate_img) + e * g.expert_stride);
#pragma nounroll
        for (unsigned r = 0; r < 32; r += 8) {
            float acc[width]{};
#pragma nounroll
            for (unsigned k = 0; k < blocks; k += 32) {
                const unsigned t = tid_now(), b = k + t % 32;
                const unsigned off = (ob * 32 + r + t / 32) * (bytes + 2) * blocks;
                uint4 q = ld_b128<3>(w, off + b * bytes);
                unsigned meta = Shared ? ld_b16<3>(w, off + blocks * bytes + 2 * b) :
                                         ld_b32<3>(w, off + blocks * bytes + 2 * (b & ~1u));
#pragma unroll
                for (unsigned base = 0; base < width; base += 6) {
                    const unsigned loader = tid_now(), j = loader / 32, l = loader % 32;
                    if (j < 6 && (own & (1u << (base + j)))) {
                        unsigned i = ((base + j) * blocks + k + l) * sizeof(v3::Q8Block);
                        x.lo[j][l] = ld_b128<0>(src, i);
                        __builtin_amdgcn_sched_barrier(0);
                        x.hi[j][l] = ld_b128<0>(src, i + 16);
                        __builtin_amdgcn_sched_barrier(0);
                        auto ss = ld_b128<0>(src, i + 32);
                        x.ss[j][l] = {ss.x, ss.y};
                    }
                    __syncthreads();
                    const unsigned lane = tid_now() % 32;
#pragma unroll
                    for (unsigned m = 0; m < 6; ++m) if (own & (1u << (base + m))) {
                        asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w), "+v"(meta));
                        const auto l = x.lo[m][lane];
                        int d = Shared ? dot_q4_bias_lo(q, l) : dot_q3_lo(q.x, q.z, l);
                        asm volatile("" : "+v"(d) :: "memory");
                        const auto h = x.hi[m][lane];
                        d = Shared ? dot_q4_bias_hi(q, h, d) : dot_q3_hi(q.y, q.z, h, d);
                        auto ss = x.ss[m][lane];
                        float v = Shared ? float(d - 8 * int(ss.y)) : fmaf(-h2f(meta >> 16), float(int(ss.y)), float(d));
                        acc[base + m] = fmaf(h2f(meta) * __uint_as_float(ss.x), v, acc[base + m]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    __syncthreads();
                }
            }
#pragma unroll
            for (unsigned m = 0; m < width; ++m) {
                float y = sum32(acc[m]);
                unsigned out = tid_now();
                if (!(out % 32)) x.y[p][m][r + out / 32] = y;
            }
        }
    }
}
#endif
VJ_V_DEV void run(const GuArgs& a) {
    const auto& g = a.gu;
    if (!valid(a) || gridDim.x != 240) { if (!threadIdx.x) v3::mark_status_sticky(g.status); return; }
    const auto s = reinterpret_cast<const Scratch __attribute__((address_space(4)))*>(a.scratch);
    const unsigned count = __builtin_amdgcn_readfirstlane(s->count);
    if (!count || count > 1 + g.M * routed) { if (!threadIdx.x) v3::mark_status_sticky(g.status); return; }
    __shared__ Tile x;
    for (unsigned task = blockIdx.x; task < count * kVerifyOutBlocks; task += 240) {
        unsigned i = task / kVerifyOutBlocks, ob = task % kVerifyOutBlocks;
        const auto& group = s->groups[i];
        unsigned own = __builtin_amdgcn_readfirstlane(group.owners), e = __builtin_amdgcn_readfirstlane(group.expert);
        if (e >= g.experts || !own || (own >> g.M)) { if (!threadIdx.x) v3::mark_status_sticky(g.status); return; }
#ifdef VJ_VERIFY_PMC
        if (i && !(own & (own - 1))) sparse(a, e, own, ob, x);
        else project(a, e, own, ob, !i, x);
#else
        if (i) project<false>(a, e, own, ob, x);
        else project<true>(a, e, own, ob, x);
#endif
        __syncthreads();
        const unsigned output = tid_now(), lane = output % 32;
#pragma nounroll
        for (unsigned m = output / 32; m < g.M; m += 8) if (own & (1u << m)) {
            float v = vswiglu(x.y[0][m][lane], x.y[1][m][lane], g.swiglu_limit);
            float mx = max32(fabsf(v));
            int code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
            unsigned mask = group.masks[m] | (!i ? 64 : 0);
            while (mask) {
                unsigned slot = __builtin_ctz(mask);
#ifdef VJ_VERIFY_PMC
                unsigned q = tile_mul(tile_mul(m, 7) + slot, kVerifyOutBlocks) + ob;
#else
                unsigned q = (m * 7 + slot) * kVerifyOutBlocks + ob;
#endif
                bool zero = !i && slot != routed;
                gptr<int8_t>(g.eaq)[q * 32 + (slot == routed ? perm_nibble(lane) : perm_stripe(lane))] = zero ? 0 : code;
                if (!lane) {
                    gptr<float>(g.eas)[q] = zero ? 0 : q8_scale(mx);
                    gptr<int>(g.easum)[q] = zero ? 0 : sum;
                }
                mask &= mask - 1;
            }
        }
        __syncthreads();
    }
}
} // namespace vjburst
#ifdef VJ_VERIFY_PMC
#define ENTRY extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(40)))
#else
#define ENTRY extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(48)))
#endif
ENTRY void vj_verify_gu_prep_m12_compact(vjburst::GuArgs a) {
    vjburst::prepare(a);
    vegajet::bar0::drain_own_stores();
}
ENTRY void vj_verify_gu_m12_compact(vjburst::GuArgs a) {
    vjburst::run(a);
    vegajet::bar0::drain_own_stores();
}
