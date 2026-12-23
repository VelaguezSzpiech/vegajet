// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_gu_prep.hiph"
#include "ops/kernels/vj_ds41_q2_moe.hpp"
#ifdef VJ_VERIFY_PMC
#include "ops/kernels/vj_ds41_verify_pmc_gu.hiph"
#endif

namespace vjverify::compact {
using namespace vjverify::dev;
using v3::kGuBlocks;
constexpr unsigned M = VJ_VERIFY_MAXM;
struct Schedule {
    VJ_V_DEV static void build_ws(const int32_t* ids, unsigned np, decltype(gptr<v3::GuScratch>(0)) s, Slot* tmp) {
        const unsigned tid = threadIdx.x, lane = tid & 63;
        const int id = lane < np ? ids[lane] : -1;
        // Four independent ballots per iteration. Only the canonical lane
        // for an expert participates in the subsequent stable counting sort.
        for (unsigned j = __builtin_amdgcn_readfirstlane(tid >> 6); j <= np; j += 4) {
            const int e = __builtin_amdgcn_readlane(id, j);
            const uint64_t mask = __builtin_amdgcn_ballot_w64(lane < np && (j == np ? id < 0 : id == e));
            if (!lane) {
                const unsigned lo = unsigned(mask) & 0x3ffff, hi = mask >> 18;
                const bool first = e >= 0 && (mask & ((1ull << j) - 1)) == 0;
                tmp[j] = Slot{j == np ? 0 : e, {lo, hi}, first ? owners(lo, hi) : 0};
            }
        }
        __syncthreads();
        if (tid < 64) {
            const Slot item = tmp[tid <= np ? tid : np];
            const unsigned n = tid < np ? __popc(item.pad) : 0;
            unsigned dst = 1, total = 1;
#pragma unroll
            for (unsigned k = M; k; --k) {
                const uint64_t group = __builtin_amdgcn_ballot_w64(n == k);
                if (n == k) dst = total + __popcll(group & ((1ull << tid) - 1));
                total += __popcll(group);
            }
            if (n || tid == np) {
                auto& slot = s->slots[n ? dst : 0];
                slot.expert = item.expert;
                slot.pairs[0] = item.pairs[0];
                slot.pairs[1] = item.pairs[1];
                slot.pad = n ? item.pad : total;
            }
        }
    }
    VJ_V_DEV static void build(const int32_t* ids, unsigned np, decltype(gptr<v3::GuScratch>(0)) s) {
        __shared__ Slot tmp[v3::kGuPairs + 1];
        build_ws(ids, np, s, tmp);
    }
};

} // namespace vjverify::compact
#ifndef VJ_COMPACT_SCHEDULE_ONLY
namespace vjverify::compact {
#ifdef VJ_VERIFY_PMC
// Consumers only read scale and sum (ds_read_b64). A uint4 pitch
// aliases lanes 0 and 8; pack out the two unused words in LDS.
using ScaleSum = uint2;
VJ_V_DEV ScaleSum pack_ss(uint4 ss) { return {ss.x, ss.y}; }
#else
using ScaleSum = uint4;
VJ_V_DEV ScaleSum pack_ss(uint4 ss) { return ss; }
#endif
struct Tile {
    static constexpr unsigned N = M < 5 ? 5 : M;
    uint4 lo[N][32], hi[N][32];
    ScaleSum ss[N][32];
    float y[2][M][32];
};
static_assert(sizeof(Tile) <= 10752);
VJ_V_DEV unsigned mul24(unsigned a, unsigned b) {
    unsigned c;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(c) : "v"(a), "s"(b));
    return c;
}
VJ_V_DEV unsigned tid_now() {
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}
struct Weight { uint4 q; unsigned meta; };

template<unsigned Bytes>
VJ_V_DEV Weight load(__amdgpu_buffer_rsrc_t w, unsigned off, unsigned b) {
    // At most eight overlapping bytes on the last block, inside this row's metadata.
    return {ld_b128<3>(w, off + b*Bytes), Bytes == 16 ? ld_b16<3>(w, off + kGuBlocks*Bytes + 2*b)
                                                      : ld_b32<3>(w, off + kGuBlocks*Bytes + 4*(b >> 1))};
}

template<unsigned Bytes>
VJ_V_DEV int low(uint4 q, uint4 a) {
    if constexpr (Bytes == 16) return dot_q4_bias_lo(q, a);
    if constexpr (Bytes == 8) return vjq2moe::half_dot(q.x, a);
    return dot_q3_lo(q.x, q.z, a);
}
template<unsigned Bytes>
VJ_V_DEV int high(uint4 q, uint4 a, int d) {
    if constexpr (Bytes == 16) return dot_q4_bias_hi(q, a, d);
    if constexpr (Bytes == 8) return vjq2moe::half_dot(q.y, a, d);
    return dot_q3_hi(q.y, q.z, a, d);
}
template<unsigned Bytes>
VJ_V_DEV float add(unsigned meta, ScaleSum ss, int d, float acc) {
    const float sc = h2f(meta) * __uint_as_float(ss.x);
    if constexpr (Bytes == 16) return fmaf(sc, float(d - 8 * int(ss.y)), acc);
    return fmaf(sc, fmaf(-h2f(meta >> 16), float(int(ss.y)), float(d)), acc);
}

template<unsigned Bytes>
VJ_V_DEV void rows(const GuArgs& a, uint64_t gate, uint64_t up, unsigned own, unsigned ob, Tile& x) {
    const auto src = make_srd(a.scratch + offsetof(v3::GuScratch, x) + (Bytes == 16 ? sizeof(v3::GuScratch::x[0]) : 0));
    const auto rg = make_srd(gate), ru = make_srd(up);
    constexpr unsigned stride = kGuBlocks * (Bytes + 2);
#pragma unroll 1
    for (unsigned r = 0; r < 32; r += 8) {
        float g[M]{}, u[M]{};
#pragma unroll 1
        for (unsigned k = 0; k < kGuBlocks; k += 32) {
            const unsigned loader = tid_now(), owner = loader >> 5, l0 = loader & 31;
            if (l0 < 16 && (own & (1u << owner))) {
                const unsigned addr = mul24(mul24(owner, kGuBlocks) + k + l0, 48);
                constexpr unsigned delta = 16*sizeof(v3::Q8Block);
                const auto l = ld_b128<0>(src, addr), h = ld_b128<0>(src, addr + 16), s = ld_b128<0>(src, addr + 32);
                const auto l1 = ld_b128<0>(src, addr + delta), h1 = ld_b128<0>(src, addr + delta + 16), s1 = ld_b128<0>(src, addr + delta + 32);
                __builtin_amdgcn_sched_barrier(0);
                x.lo[owner][l0] = l;
                x.hi[owner][l0] = h;
                x.ss[owner][l0] = pack_ss(s);
                x.lo[owner][l0+16] = l1;
                x.hi[owner][l0+16] = h1;
                x.ss[owner][l0+16] = pack_ss(s1);
            }
            const unsigned t = tid_now(), lane = t & 31;
            const unsigned off = mul24(32*ob + r + (t >> 5), stride);
            auto wg = load<Bytes>(rg, off, k + lane);
            auto wu = load<Bytes>(ru, off, k + lane);
            __syncthreads();
            asm volatile("" :: "v"(wg.q.w), "v"(wu.q.w));
#pragma unroll
            for (unsigned m = 0; m < M; ++m) if (own & (1u << m)) {
                asm volatile("" : "+v"(wg.q.x), "+v"(wg.q.y), "+v"(wg.q.z), "+v"(wg.q.w), "+v"(wg.meta),
                                   "+v"(wu.q.x), "+v"(wu.q.y), "+v"(wu.q.z), "+v"(wu.q.w), "+v"(wu.meta));
                const auto l = x.lo[m][lane];
                int dg = low<Bytes>(wg.q, l), du = low<Bytes>(wu.q, l);
                asm volatile("" : "+v"(dg), "+v"(du) :: "memory");
                const auto h = x.hi[m][lane];
                dg = high<Bytes>(wg.q, h, dg);
                du = high<Bytes>(wu.q, h, du);
                const auto ss = x.ss[m][lane];
                g[m] = add<Bytes>(wg.meta, ss, dg, g[m]);
                u[m] = add<Bytes>(wu.meta, ss, du, u[m]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads(); // Retire tile readers before any wave reuses lo/hi/ss.
        }
#pragma unroll
        for (unsigned m = 0; m < M; ++m) if (own & (1u << m)) {
            const float gv = sum32(g[m]), uv = sum32(u[m]);
            const unsigned t = tid_now(), half = t >> 5;
            if (!(t & 31)) {
                x.y[0][m][r + half] = gv;
                x.y[1][m][r + half] = uv;
            }
        }
    }
}

// A singleton can retain all five stripes in the same LDS allocation. No
// re-staging or barriers between row groups; two bursts cover the entire K.
template<unsigned Bytes, unsigned First, unsigned Count>
VJ_V_DEV void single_burst(__amdgpu_buffer_rsrc_t rg, __amdgpu_buffer_rsrc_t ru,
                           unsigned off, const Tile& x, float& g, float& u) {
    const unsigned lane = tid_now() & 31;
    Weight wg[Count], wu[Count];
#pragma unroll
    for (unsigned j = 0; j < Count; ++j) {
        wg[j] = load<Bytes>(rg, off, lane + (First+j)*32);
        wu[j] = load<Bytes>(ru, off, lane + (First+j)*32);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (unsigned j = 0; j < Count; ++j) {
        asm volatile("" :: "v"(wg[j].q.w), "v"(wu[j].q.w));
        const auto l = x.lo[First+j][lane];
        int dg = low<Bytes>(wg[j].q, l), du = low<Bytes>(wu[j].q, l);
        asm volatile("" : "+v"(dg), "+v"(du) :: "memory");
        const auto h = x.hi[First+j][lane];
        dg = high<Bytes>(wg[j].q, h, dg);
        du = high<Bytes>(wu[j].q, h, du);
        const auto ss = x.ss[First+j][lane];
        g = add<Bytes>(wg[j].meta, ss, dg, g);
        u = add<Bytes>(wu[j].meta, ss, du, u);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template<unsigned Bytes>
VJ_V_DEV void single(const GuArgs& a, uint64_t gate, uint64_t up, unsigned m, unsigned ob, Tile& x) {
    // The prior task's epilogue reads only y, disjoint from this stage.
    const unsigned tid = tid_now();
    if (tid < 32) {
        const auto src = make_srd(a.scratch + offsetof(v3::GuScratch, x) + m*kGuBlocks*sizeof(v3::Q8Block));
        const unsigned addr = mul24(tid, 48);
        uint4 l[5], h[5], ss[5];
#pragma unroll
        for (unsigned b = 0; b < 5; ++b) {
            l[b] = ld_b128<0>(src, addr + b*1536);
            h[b] = ld_b128<0>(src, addr + b*1536 + 16);
            ss[b] = ld_b128<0>(src, addr + b*1536 + 32);
            if (b == 1 || b == 4) {
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (unsigned j = b == 1 ? 0 : 2; j <= b; ++j) {
                    x.lo[j][tid] = l[j]; x.hi[j][tid] = h[j]; x.ss[j][tid] = pack_ss(ss[j]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
    __syncthreads();
    const auto rg = make_srd(gate), ru = make_srd(up);
#pragma unroll 1
    for (unsigned r = 0; r < 32; r += 8) {
        const unsigned row = r + (tid_now() >> 5);
        const unsigned off = mul24(32*ob + row, kGuBlocks*(Bytes+2));
        float g = 0, u = 0;
#ifdef VJ_VERIFY_PMC
        single_burst<Bytes,0,2>(rg, ru, off, x, g, u);
        single_burst<Bytes,2,2>(rg, ru, off, x, g, u);
        single_burst<Bytes,4,1>(rg, ru, off, x, g, u);
#else
        single_burst<Bytes,0,3>(rg, ru, off, x, g, u);
        single_burst<Bytes,3,2>(rg, ru, off, x, g, u);
#endif
        const float gv = sum32(g), uv = sum32(u);
        if (!(tid_now() & 31)) {
            x.y[0][m][row] = gv;
            x.y[1][m][row] = uv;
        }
    }
}

template<unsigned Bytes>
VJ_V_DEV void compute(const GuArgs& a) {
    const auto& g = a.gu;
    const unsigned tid = threadIdx.x;
    if (!v3::gu_valid<false,true>(a) || g.q3_stride != kGuBlocks*(Bytes+2) ||
        g.expert_stride < uint64_t(g.q3_stride)*kVerifyInter || blockDim.x != v3::kThreads ||
        gridDim.x != kGrid || blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) {
        if (!tid && !blockIdx.x) v3::mark_status_sticky(g.status);
        return;
    }
    // Immutable for this entire dispatch: prep publishes before the AQL barrier.
    const auto s = reinterpret_cast<const v3::GuScratch __attribute__((address_space(4)))*>(a.scratch);
    const unsigned count = __builtin_amdgcn_readfirstlane(s->slots[0].pad);
    if (!count || count > 1 + g.M*kVerifyRouted) {
        if (!tid && !blockIdx.x) v3::mark_status_sticky(g.status);
        return;
    }
    __shared__ Tile x;
#pragma unroll 1
    for (unsigned task = blockIdx.x; task < count*kVerifyOutBlocks; task += kGrid) {
        const unsigned i = task / kVerifyOutBlocks, ob = task % kVerifyOutBlocks;
        const auto& slot = s->slots[i];
        const unsigned e = __builtin_amdgcn_readfirstlane(slot.expert);
        const unsigned own = i ? __builtin_amdgcn_readfirstlane(slot.pad) : (1u << g.M) - 1;
        if (e >= g.experts || !own || (own >> g.M)) {
            if (!tid) v3::mark_status_sticky(g.status);
            return;
        }
        if (!i) rows<16>(a, g.sh_gate_img, g.sh_up_img, own, ob, x);
        else {
            const uint64_t off = uint64_t(e)*g.expert_stride;
            if (!(own & (own-1))) single<Bytes>(a, g.gate_img + off, g.up_img + off, __builtin_ctz(own), ob, x);
            else rows<Bytes>(a, g.gate_img + off, g.up_img + off, own, ob, x);
        }
        __syncthreads();
        const unsigned lo = __builtin_amdgcn_readfirstlane(slot.pairs[0]);
        const unsigned hi = __builtin_amdgcn_readfirstlane(slot.pairs[1]);
        const unsigned output = tid_now(), lane = output & 31, m = output >> 5;
        if (own & (1u << m)) {
            const unsigned mask = (m < 3 ? lo : hi) >> (6*(m % 3));
            const float v = vswiglu(x.y[0][m][lane], x.y[1][m][lane], g.swiglu_limit);
            const float mx = max32(fabsf(v));
            const int code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
            const auto store = [&](unsigned j, unsigned p, bool zero) {
                const unsigned q = mul24(m, kVerifySlots*kVerifyOutBlocks) + j*kVerifyOutBlocks + ob;
                gptr<int8_t>(g.eaq)[q*32 + p] = zero ? 0 : code;
                if (!lane) {
                    gptr<float>(g.eas)[q] = zero ? 0 : q8_scale(mx);
                    gptr<int32_t>(g.easum)[q] = zero ? 0 : sum;
                }
            };
            if (!i) store(kVerifyRouted, perm_nibble(lane), false);
            for (unsigned j = 0; j < kVerifyRouted; ++j)
                if (mask & (1u << j)) store(j, perm_stripe(lane), !i);
        }
    }
}
} // namespace vjverify::compact

#if VJ_VERIFY_MAXM == 2
#define GU_PREP vj_verify_gu_prep_m2_compact
#define GU_Q3 vj_verify_gu_m2_compact
#define GU_Q2 vj_verify_gu_m2_q2
#define GU_REGS 40
#elif VJ_VERIFY_MAXM == 3 && defined(VJ_VERIFY_PMC)
#define GU_REGS 40
#elif VJ_VERIFY_MAXM == 4
#define GU_PREP vj_verify_gu_prep_m4_compact
#define GU_Q3 vj_verify_gu_m4_compact
#define GU_Q2 vj_verify_gu_m4_q2
#define GU_REGS 40
#elif VJ_VERIFY_MAXM == 6
#define GU_PREP vj_verify_gu_prep_m6_compact
#define GU_Q3 vj_verify_gu_m6_compact
#define GU_Q2 vj_verify_gu_m6_q2
#ifdef VJ_VERIFY_PMC
#define GU_REGS 40
#else
#define GU_REGS 48
#endif
#endif
#define GU_KERNEL extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(GU_REGS)))
#ifdef VJ_VERIFY_PMC
#undef GU_Q3
#if VJ_VERIFY_MAXM == 2
#define GU_Q3 vj_verify_pmc_gu2
#elif VJ_VERIFY_MAXM == 3
#define GU_Q3 vj_verify_pmc_gu3
#elif VJ_VERIFY_MAXM == 4
#define GU_Q3 vj_verify_pmc_gu4
#else
#define GU_Q3 vj_verify_pmc_gu6
#endif
#else
GU_KERNEL void GU_PREP(vjverify::compact::GuArgs a) {
    vjverify::v3::prep_gu<true,vjverify::compact::Schedule>(a);
    vegajet::bar0::drain_own_stores();
}
#endif
#ifdef VJ_VERIFY_PMC
GU_KERNEL void GU_Q3(vjverify::compact::GuArgs a) {
    vjverify::pmcgu::compute<VJ_VERIFY_MAXM>(a);
    vegajet::bar0::drain_own_stores();
}
#else
GU_KERNEL void GU_Q3(vjverify::compact::GuArgs a) {
    vjverify::compact::compute<12>(a);
    vegajet::bar0::drain_own_stores();
}
#endif
#ifndef VJ_VERIFY_PMC
GU_KERNEL void GU_Q2(vjverify::compact::GuArgs a) {
    vjverify::compact::compute<8>(a);
    vegajet::bar0::drain_own_stores();
}
#endif
#endif // !VJ_COMPACT_SCHEDULE_ONLY
