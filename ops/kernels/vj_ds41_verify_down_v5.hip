// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "vj_ds41_verify_m.hip"
#include "vj_ds41_verify_sol_v2.hpp"
#ifdef VJ_VERIFY_M12
#include "vj_ds41_verify_m12.hpp"
#endif

#ifdef VJ_VERIFY_PMC
#include "vj_ds41_verify_pmc.hpp"
#ifdef VJ_VERIFY_M12
#include "vj_ds41_verify_pmc_routes.hiph"
#define vj_verify_down_v5_m12 vj_verify_pmc_down12
#else
#if !defined(VJ_VERIFY_MAXM)
#define VJ_VERIFY_MAXM 6
#endif
#include "ops/kernels/vj_ds41_verify_pmc_down.hiph"
#if VJ_VERIFY_MAXM == 2
#define vj_verify_down_v5 vj_verify_pmc_down2
#elif VJ_VERIFY_MAXM == 3
#define vj_verify_down_v5 vj_verify_pmc_down3
#elif VJ_VERIFY_MAXM == 4
#define vj_verify_down_v5 vj_verify_pmc_down4
#else
#define vj_verify_down_v5 vj_verify_pmc_down6
#endif
#endif
#endif

namespace vjverify::downv5 {
using namespace dev;
using namespace downv3;
struct Group {
    unsigned id, count;
#ifdef VJ_VERIFY_M12
    uint16_t owners[vjburst::width];
#else
    uint16_t owners[6];
#endif
};
struct Act {
    uint4 q[48];
    unsigned sc[24], sum[24];
#if defined(VJ_VERIFY_PMC) && !defined(VJ_VERIFY_M12)
    // The narrow gather uses two loaders per owner, not four.
    unsigned pad[8];
#endif
    VJ_V_DEV static unsigned index(unsigned k, unsigned half) {
#ifdef VJ_VERIFY_PMC
        return vjpmc::down_index(k, half);
#else
        return 2 * k + half;
#endif
    }
};
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
// Wave 3 writes sc[0,12], sum[0,12] per owner. The next owner's
// 16-bank displacement fills the other half of the b128 write octet.
static_assert(sizeof(Act) == 240 * sizeof(unsigned));
#endif
struct Weight {
    uint4 q;
    unsigned meta;
};

template <bool Shared> VJ_V_DEV float dot(Weight w, const Act& x, unsigned k, float acc) {
    auto q = w.q;
    auto meta = w.meta;
    asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w), "+v"(meta));
    int d;
    if constexpr (Shared)
        d = dot_q4_bias_lo(q, x.q[Act::index(k, 0)]);
    else
        d = dot_q3_lo(q.x, q.z, x.q[Act::index(k, 0)]);
#if !defined(VJ_VERIFY_M12) || !defined(VJ_VERIFY_PMC)
    asm volatile("" : "+v"(d)::"memory");
#endif
    if constexpr (Shared)
        d = dot_q4_bias_hi(q, x.q[Act::index(k, 1)], d);
    else
        d = dot_q3_hi(q.y, q.z, x.q[Act::index(k, 1)], d);
    const uint2 ss{x.sc[k], x.sum[k]};
    const float scale = h2f(meta) * __uint_as_float(ss.x);
    if constexpr (Shared)
        return fmaf(scale, float(d - 8 * int(ss.y)), acc);
    else
        return fmaf(scale, float(d) - h2f(meta >> 16) * float(int(ss.y)), acc);
}

template <bool Shared>
VJ_V_DEV void tile(const Args& a, const Group& g, unsigned n, unsigned row, Act* act, const float* route) {
    constexpr unsigned width = Shared ? 16 : 12, stride = kBlocks * (width + 2);
    const auto rs = make_srd(
        (Shared ? a.sh_down_img : a.down_img + a.expert_stride * __builtin_amdgcn_readfirstlane(g.id)) + row * stride);
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
    // Restore the 256-thread bound after rematerialization for u24 addressing.
    t &= kThreads - 1;
#endif
    const unsigned off = (t / 8) * stride, b = t % 8;
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
    // Three waves: 16 lanes per owner, one octet per half. Wave 3:
    // four lanes per owner, a pair per metadata stream. Each loader
    // carries only three x4s alongside the three resident weights.
    const bool codes = t < 192;
    const unsigned o = codes ? t / 16 : (t & 63) / 4;
    uint4 burst[3]; // Loaded and published under the same owner predicate.
    if (o < n) {
        const unsigned base = activation_slot(g.owners[o]) * kBlocks;
        if (codes) {
            const unsigned off = (base + b) * 32 + (t & 8) * 2;
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) burst[j] = ld_b128<0>(make_srd(a.eaq), off + j * 256);
        } else {
            const unsigned off = (base + (t & 1) * 12) * 4;
            if (t & 2) {
#pragma unroll
                for (unsigned j = 0; j < 3; ++j) burst[j] = ld_b128<0>(make_srd(a.easum), off + j * 16);
            } else {
#pragma unroll
                for (unsigned j = 0; j < 3; ++j) burst[j] = ld_b128<0>(make_srd(a.eas), off + j * 16);
            }
        }
    }
#endif
    Weight w[3];
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const unsigned k = b + j * 8, meta = off + width * kBlocks;
        // Q3's fourth word overlaps the next block or this row's metadata.
        w[j].q = ld_b128<2>(rs, off + width * k);
        if constexpr (Shared)
            w[j].meta = ld_b16<2>(rs, meta + k * 2);
        else
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
            // Pair adjacent blocks once; fold each stripe into the MUBUF immediate.
            w[j].meta = ld_b32<2>(rs, meta + (b & ~1u) * 2 + j * 16);
#else
            w[j].meta = ld_b32<2>(rs, meta + (k & ~1u) * 2);
#endif
    }
    __builtin_amdgcn_sched_barrier(0);
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
    if (o < n) {
        if (codes) {
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) act[o].q[Act::index(b + 8*j, (t >> 3) & 1)] = burst[j];
        } else {
            unsigned* dst = (t & 2) ? act[o].sum : act[o].sc;
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) __builtin_memcpy(dst + (t & 1)*12 + 4*j, &burst[j], 16);
        }
    }
    __syncthreads();
#else
    asm volatile("" ::"v"(w[0].q.w), "v"(w[1].q.w), "v"(w[2].q.w), "v"(w[0].meta), "v"(w[1].meta), "v"(w[2].meta)
                 : "memory");
#endif
#pragma nounroll
    for (unsigned o = 0; o < n; ++o) {
        float sum = dot<Shared>(w[0], act[o], b, 0.f);
        sum = dot<Shared>(w[1], act[o], b + 8, sum);
        sum = sum8(dot<Shared>(w[2], act[o], b + 16, sum));
        if (!b) {
            auto out = gptr<float>(a.partial);
            if constexpr (Shared)
                out[vjsol::slot_offset(a.M, o, kRouted, row + t / 8)] = sum;
            else {
                unsigned own = __builtin_amdgcn_readfirstlane(g.owners[o]);
                unsigned m = token_of(own), mask = slots_of(own);
                do {
                    unsigned s = __builtin_ctz(mask);
                    out[vjsol::slot_offset(a.M, m, s, row + t / 8)] = sum * route[m * kRouted + s];
                    mask &= mask - 1;
                } while (mask);
            }
        }
    }
}

VJ_V_DEV bool compute(const Args& a) {
    const unsigned tid = threadIdx.x, M = a.M, np = M * kRouted;
#ifdef VJ_VERIFY_M12
    if (M <= 6 || M > vjburst::width || gridDim.x != vjsol::workers || blockDim.x != kThreads ||
        !a.experts || !a.partial || !a.eaq || !a.eas || !a.easum || !a.down_img || !a.sh_down_img ||
        !a.idx || !a.w || a.coprune_flags) return false;
#ifdef VJ_VERIFY_PMC
    // Compile the immutable schedule once, not once per row task. The
    // publication barrier below ends candidate use before any Act writes.
    __shared__ union {
        struct {
            vjburst::Group candidates[vjburst::pairs + 1];
            unsigned positions[vjburst::pairs + 1];
        } prep;
        Act act[vjburst::width];
    } storage;
    auto& candidates = storage.prep.candidates;
    auto& act = storage.act;
    __shared__ Group groups[vjburst::pairs + 1];
#else
    __shared__ vjburst::Group candidates[vjburst::pairs + 1];
    __shared__ unsigned order[vjburst::pairs + 1];
    __shared__ Act act[vjburst::width];
    __shared__ Group current;
#endif
    __shared__ unsigned live, invalid;
    __shared__ int ids[vjburst::pairs];
    __shared__ float route[vjburst::pairs];
    if (!tid) invalid = 0;
    __syncthreads();
    if (tid < np) {
        route[tid] = gptr<const float>(a.w)[tid];
        int e = gptr<const int>(a.idx)[tid];
        if (e >= 0 && unsigned(e) >= a.experts) atomicOr(&invalid, 1u);
        ids[tid] = route[tid] == 0 ? -1 : e;
    }
    __syncthreads();
    if (invalid) return false;
#ifdef VJ_VERIFY_PMC
    auto& positions = storage.prep.positions;
    vjpmc::classify(ids, np, candidates, positions);
    if (tid <= np && candidates[tid].owners) {
        const auto& c = candidates[tid];
        const unsigned pos = positions[tid];
        auto& dst = groups[pos];
        dst.id = c.expert;
        dst.count = __popc(c.owners);
        unsigned j = 0;
#pragma nounroll
        for (unsigned bits = c.owners; bits; bits &= bits - 1) {
            const unsigned m = __builtin_ctz(bits);
            dst.owners[j++] = owner(m, tid == np ? 64 : c.masks[m]);
        }
        if (tid == np) live = pos;
    }
#else
    if (tid <= np) vjburst::collect(ids, np, tid, candidates[tid]);
    __syncthreads();
    if (tid <= np && candidates[tid].owners) {
        unsigned dst = vjburst::rank(candidates, np, tid) - 1;
        order[dst] = tid;
        if (tid == np) live = dst;
    }
#endif
    int id = tid < np ? ids[tid] : -1;
#else
    const bool cp = a.coprune_flags & vjcoprune::kFlagEnabled;
    const bool am = a.coprune_flags & vjcoprune::kFlagAcceptMoe;
    if (M < 1 || M > 6 || gridDim.x != vjsol::workers || !a.experts || !a.partial || !a.eaq || !a.eas || !a.easum ||
        !a.down_img || !a.sh_down_img || !a.idx || !a.w || (am && !a.commit) ||
        ((cp || am) && (!a.coprune_kmin || a.coprune_kmin > 6 || !(a.coprune_wmin >= 0.f))))
        return false;
    __shared__ Group groups[37];
    __shared__ Act act[6];
    __shared__ float route[36], renorm[6];
    __shared__ unsigned live, bad;
    __shared__ vjcoprune::Workspace ws;
    int id = -1;
    float r = 0;
    if (tid < 64) {
        // Four consecutive pairs per loading lane. For odd M the final
        // vector overlaps by two pairs rather than reading past the arena.
        uint4 ids{}, weights{};
        if (tid * 4 < np) {
            unsigned start = min(tid * 4, np - 4);
            ids = ld_b128<0>(make_srd(a.idx), start * 4);
            weights = ld_b128<0>(make_srd(a.w), start * 4);
        }
        unsigned j = tid - min(tid & ~3u, np - 4);
        using Vec = unsigned __attribute__((ext_vector_type(4)));
        Vec iv{}, wv{};
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            iv[k] = __shfl(__builtin_bit_cast(Vec, ids)[k], tid / 4, 64);
            wv[k] = __shfl(__builtin_bit_cast(Vec, weights)[k], tid / 4, 64);
        }
        if (tid < np) {
            id = int(iv[j]);
            r = __uint_as_float(wv[j]);
            if (!cp && !am && r == 0) id = -1;
        }
    }
    if (tid < 64) {
        const auto invalid = __ballot(id >= 0 && unsigned(id) >= a.experts);
        if (!tid) bad = invalid != 0;
    }
    __syncthreads();
    if (bad) return false;
    if (cp || am) {
        const float pos = id >= 0 && r > 0 ? r : 0;
        if (tid < np) {
            ws.id[tid] = id;
            ws.w[tid] = pos;
            ws.flags[tid] = id >= 0 ? vjcoprune::kPairActive : 0u;
        }
        if (tid < 64) {
            float total = 0;
#pragma unroll
            for (unsigned j = 0; j < 6; ++j)
                total += __shfl(pos, (tid * 6 + j) & 63, 64);
            if (tid < M) ws.tok_sum[tid] = total;
        }
        __syncthreads();
        if (am)
            vjcoprune::device_select_acceptmoe_ws(&ws, M, 6, a.coprune_kmin, a.coprune_wmin, a.commit, renorm);
        else
            vjcoprune::device_select_ws(&ws, M, 6, a.coprune_kmin, a.coprune_max_unique, a.coprune_wmin, renorm);
        if (tid < np) {
            if (!(ws.flags[tid] & vjcoprune::kPairAdmitted)) id = -1;
            r *= renorm[tid / 6];
        }
    }
    if (tid < np) route[tid] = r;
    if (tid < 64) {
        auto remaining = __ballot(id >= 0);
        unsigned u = 0;
        while (remaining) {
            const int expert = __builtin_amdgcn_readlane(id, __builtin_ctzll(remaining));
            const auto pairs = __ballot(id == expert);
            if (tid < M) {
                unsigned n = compact(pairs, tid, groups[u].owners);
                if (!tid) {
                    groups[u].id = expert;
                    groups[u].count = n;
                }
            }
            remaining &= ~pairs;
            ++u;
        }
        if (tid < M) groups[u].owners[tid] = owner(tid, 64);
        if (!tid) {
            groups[u].count = M;
            live = u;
        }
    }
#endif
    __syncthreads();
    // Disjoint from every task. Overlap the stores with activation reads.
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
    if (tid < np && id < 0) {
        const unsigned plane = vjburst::down_plane(tid, M);
        for (unsigned j = blockIdx.x; j < kDim / 4; j += vjsol::workers)
            gptr<uint4>(a.partial)[plane * (kDim / 4) + j] = make_uint4(0, 0, 0, 0);
    }
#else
    if (tid < np && id < 0)
        for (unsigned j = blockIdx.x; j < kDim / 4; j += vjsol::workers)
            gptr<uint4>(a.partial)[vjsol::slot_offset(M, tid / 6, tid % 6, j * 4) / 4] = make_uint4(0, 0, 0, 0);
#endif
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
    unsigned previous = 0;
    bool high = false;
#endif
    const unsigned shared = __builtin_amdgcn_readfirstlane(live);
    auto x = make_srd(a.eaq), xs = make_srd(a.eas), sums = make_srd(a.easum);
#pragma nounroll
    for (unsigned task = blockIdx.x; task < (shared + 1) * kGrid; task += vjsol::workers) {
        unsigned u = vjsol::task_expert(task), row = vjsol::task_row(task);
#if defined(VJ_VERIFY_M12) && !defined(VJ_VERIFY_PMC)
        const auto& c = candidates[order[u]];
        const unsigned mask = c.owners;
        if (!tid) { current.id = c.expert; current.count = __popc(mask); }
        if (tid < M && (mask & (1u << tid)))
            current.owners[__popc(mask & ((1u << tid) - 1))] = owner(tid, u == shared ? 64 : c.masks[tid]);
        __syncthreads();
        const auto& g = current;
#else
        const auto& g = groups[u];
#endif
        unsigned n = __builtin_amdgcn_readfirstlane(g.count);
#if !defined(VJ_VERIFY_M12) || !defined(VJ_VERIFY_PMC)
        unsigned t = tid;
        asm volatile("" : "+v"(t));
        // Two lanes per owner each gather twelve scale/sum pairs.
        if (t < 2 * n) {
            const unsigned start = (t % 2) * 12, who = t / 2;
            const unsigned off = (activation_slot(g.owners[who]) * kBlocks + start) * 4;
            uint4 sc[3], sum[3];
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) {
                sc[j] = ld_b128<0>(xs, off + j * 16);
                sum[j] = ld_b128<0>(sums, off + j * 16);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) {
                __builtin_memcpy(act[who].sc + start + j * 4, &sc[j], 16);
                __builtin_memcpy(act[who].sum + start + j * 4, &sum[j], 16);
            }
        }
        // Wave 1 issues the activation burst independently of wave 0's
        // scale/sum loads. Unsigned wrap excludes the first wave here.
        unsigned o = (t - 64u) / 8, b = t % 8;
        if (o < n) {
            unsigned ai = activation_slot(g.owners[o]) * kBlocks + b;
            uint4 lo[3], hi[3];
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) {
                lo[j] = ld_b128<0>(x, ai * 32 + j * 256);
                hi[j] = ld_b128<0>(x, ai * 32 + j * 256 + 16);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) {
                act[o].q[Act::index(b + 8 * j, 0)] = lo[j];
                act[o].q[Act::index(b + 8 * j, 1)] = hi[j];
            }
        }
        __syncthreads();
        Act* stage = act;
#else
        // Only overlapping neighbours need a second rendezvous. Otherwise
        // the last partial stores can overlap the next gather.
        const auto window = vjburst::down_stage(previous, n, high);
        if (window.retire) __syncthreads();
        Act* stage = act + window.first;
        previous = n;
        high = !high;
#endif
        if (u == shared)
            tile<true>(a, g, n, row, stage, route);
        else
            tile<false>(a, g, n, row, stage, route);
#if !defined(VJ_VERIFY_M12) || !defined(VJ_VERIFY_PMC)
        __syncthreads();
#endif
    }
    return true;
}
#if defined(VJ_VERIFY_M12) && defined(VJ_VERIFY_PMC)
extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(40))) void vj_verify_down_v5_m12(Args a) {
#elif defined(VJ_VERIFY_M12)
extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(48))) void vj_verify_down_v5_m12(Args a) {
#else
extern "C" __global__ __launch_bounds__(256, 6) __attribute__((amdgpu_num_vgpr(40))) void vj_verify_down_v5(Args a) {
#endif
#if defined(VJ_VERIFY_PMC) && !defined(VJ_VERIFY_M12)
    if (!vjverify::pmcdown::compute<VJ_VERIFY_MAXM>(a) && !threadIdx.x && a.status)
        vegajet::bar0::store_nt4(a.status, 2u);
#else
    if (!compute(a) && !threadIdx.x && a.status) vegajet::bar0::store_nt4(a.status, 2u);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}
#if !defined(VJ_VERIFY_M12) && !defined(VJ_VERIFY_PMC)
// Dispatch fence rather than global election/spin. Plane zero becomes the
// original contiguous [M,D] partial consumed by the unmodified AR packet.
extern "C" __global__ __launch_bounds__(vjsol::combine_threads, 6) void vj_verify_down_v5_combine(Args a) {
    using F4 = float __attribute__((ext_vector_type(4)));
    if (gridDim.x == vjsol::combine_grid(a.M)) {
        auto p = gptr<F4>(a.partial) + blockIdx.x * vjsol::combine_threads + threadIdx.x;
        F4 v[7];
#pragma unroll
        for (unsigned j = 0; j < 7; ++j)
            v[j] = p[j * a.M * (kDim / 4)];
        __builtin_amdgcn_sched_barrier(0);
        F4 y;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            y[i] = combine7(v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i], v[6][i]);
        if (!*gptr<const unsigned>(a.status)) *p = y;
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#endif
} // namespace vjverify::downv5
