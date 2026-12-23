// SPDX-License-Identifier: AGPL-3.0-only
// Included by vj_ds41_verify_router_onepass.hip for the wide ABI only.
#include "vj_ds41_router_groups.hpp"
namespace vjds41verifyonepass::dev {
// No split-K: every dot uses exactly the reference lane partition and FMA order.
template <unsigned T, unsigned R> VJ_OP_DEV void tile(const Args& a, unsigned m, unsigned row, unsigned lane) {
    if (row >= a.n_experts) return;
    const unsigned d = a.dim, n = d / 8;
    auto wp = __builtin_amdgcn_make_buffer_rsrc((void*)a.w, short(0), a.n_experts * d * 2, 0x27000);
    auto xp = __builtin_amdgcn_make_buffer_rsrc((void*)a.x, short(0), a.M * d * 4, 0x27000);
    float acc[R][T] = {};
#pragma nounroll
    for (unsigned c = lane; c < n; c += (T == 1 ? 128 : 64)) {
        // Small-M path: two Wave64 stripes in flight, one serial FMA chain.
        if constexpr (T == 1) {
            unsigned next = c + 64 < n ? c + 64 : c;
            U4 w0 = __builtin_amdgcn_raw_buffer_load_b128(wp, c * 16, row * d * 2, 0);
            U4 w1 = __builtin_amdgcn_raw_buffer_load_b128(wp, next * 16, row * d * 2, 0);
            auto load = [&](unsigned off) {
                return __builtin_bit_cast(F4, __builtin_amdgcn_raw_buffer_load_b128(xp, off, m * d * 4, 0));
            };
            F4 x0 = load(c * 32), x1 = load(c * 32 + 16), x2 = load(next * 32), x3 = load(next * 32 + 16);
            __builtin_amdgcn_sched_barrier(0);
            dot4(w0.x, w0.y, x0, acc[0][0]);
            dot4(w0.z, w0.w, x1, acc[0][0]);
            float both = acc[0][0];
            dot4(w1.x, w1.y, x2, both);
            dot4(w1.z, w1.w, x3, both);
            if (c + 64 < n) acc[0][0] = both;
            continue;
        }
        U4 w[R];
        F4 x[T][2];
#pragma unroll
        for (unsigned r = 0; r < R; ++r)
            w[r] =
                __builtin_amdgcn_raw_buffer_load_b128(wp, c * 16, (row + r < a.n_experts ? row + r : row) * d * 2, 0);
#pragma unroll
        for (unsigned t = 0; t < T; ++t) {
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
                x[t][j] = __builtin_bit_cast(F4, __builtin_amdgcn_raw_buffer_load_b128(
                                                     xp, c * 32 + j * 16, (m + t < a.M ? m + t : m) * d * 4, 0));
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t) {
                dot4(w[r].x, w[r].y, x[t][0], acc[r][t]);
                dot4(w[r].z, w[r].w, x[t][1], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (unsigned mask = 32; mask; mask >>= 1) {
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t)
                acc[r][t] += __shfl_xor(acc[r][t], mask, 64);
        }
    }
    if (!lane) {
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t)
                if (row + r < a.n_experts && m + t < a.M)
                    __builtin_nontemporal_store(acc[r][t],
                                                (Global<float>)a.logits + size_t(m + t) * a.logits_stride + row + r);
        }
    }
}

// The original launch has no extra WGs for token tiles. Keep the whole
// token bundle in registers and issue all XORs of a given depth together.
VJ_OP_DEV void bundled(const Args& a, unsigned row, unsigned lane) {
    if (row >= a.n_experts) return;
    auto wp = __builtin_amdgcn_make_buffer_rsrc((void*)a.w, short(0), a.n_experts * a.dim * 2, 0x27000);
    auto xp = __builtin_amdgcn_make_buffer_rsrc((void*)a.x, short(0), a.M * a.dim * 4, 0x27000);
    float acc[12] = {};
#pragma nounroll
    for (unsigned c = lane; c < a.dim / 8; c += 64) {
        U4 w = __builtin_amdgcn_raw_buffer_load_b128(wp, c * 16, row * a.dim * 2, 0);
        dot_group<0, 2>(xp, c, w, a, acc);
        dot_group<2, 2>(xp, c, w, a, acc);
        dot_group<4, 2>(xp, c, w, a, acc);
        dot_group<6, 3>(xp, c, w, a, acc);
        dot_group<9, 3>(xp, c, w, a, acc);
    }
#pragma unroll
    for (unsigned mask = 32; mask; mask >>= 1) {
#pragma unroll
        for (unsigned m = 0; m < 12; ++m)
            acc[m] += __shfl_xor(acc[m], mask, 64);
    }
    if (!lane) {
#pragma unroll
        for (unsigned m = 0; m < 12; ++m)
            if (m < a.M)
                __builtin_nontemporal_store(acc[m], (Global<float>)a.logits + size_t(m) * a.logits_stride + row);
    }
}

// Four independent wave elections. Four or six consecutive IDs per lane: among lanes
// tying for maximum ordered score the first set bit always has the least ID.
VJ_OP_DEV void elect(const Args& a, unsigned m, unsigned lane, unsigned* ord, float* raw, unsigned* winners) {
    unsigned key[6], live = 0;
    unsigned base = lane * (a.n_experts <= 256 ? 4u : 6u);
#pragma unroll
    for (unsigned j = 0; j < 6; ++j) {
        unsigned e = base + j;
        bool valid = e < a.n_experts && (j < 4 || a.n_experts > 256);
        key[j] = valid ? ord[e] : 0;
        if (valid) live |= 1u << j;
    }
    unsigned id = 0;
#pragma nounroll
    for (unsigned k = 0; k < 6; ++k) {
        unsigned best = 0;
#pragma unroll
        for (unsigned j = 0; j < 6; ++j)
            best = max(best, key[j]);
        // All lanes participate; use the full-wave OCKL DPP primitive directly.
        unsigned win = __ockl_wfred_max_u32(best);
        unsigned owner = __ffsll(__ballot(best == win && live)) - 1;
        unsigned eq = 0;
#pragma unroll
        for (unsigned j = 0; j < 6; ++j)
            if (key[j] == win) eq |= 1u << j;
        unsigned pos = __ffs(eq & live) - 1;
        unsigned pick = __shfl(base + pos, owner, 64);
        if (lane == k) id = pick;
        if (lane == owner) {
            live &= ~(1u << pos);
#pragma unroll
            for (unsigned j = 0; j < 6; ++j)
                if (pos == j) key[j] = 0;
        }
    }
    float s = raw[id], sum = 0;
#pragma unroll
    for (unsigned j = 0; j < 6; ++j)
        sum += __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(s), j));
    if (lane < 6) {
        winners[m * 6 + lane] = id;
        size_t slot = size_t(m) * a.slot_stride + lane;
        __builtin_nontemporal_store(int(id), (Global<int>)a.ids + slot);
        __builtin_nontemporal_store((s / (sum + 1e-20f)) * a.route_scale, (Global<float>)a.weights + slot);
    }
    if (!lane && a.k_eff) __builtin_nontemporal_store(6, (Global<int>)a.k_eff + m);
}
} // namespace vjds41verifyonepass::dev

VJ_OP_DEV void route_tiled(const vjds41verifyonepass::Args& a, uint64_t groups_out) {
    using namespace vjds41verifyonepass;
    using namespace vjds41verifyonepass::dev;
    unsigned tid = threadIdx.x, lane = tid & 63, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    unsigned E = a.n_experts, M = a.M, groups = gridDim.x;
    if (!M || M > 12 || E < 6 || E > 384 || !a.dim || a.dim > 5120 || (a.dim & 7) || a.logits_stride < E ||
        a.slot_stride < 6 || !a.x || !a.w || !a.logits || !a.bias || !a.ids || !a.weights || !a.count ||
        !(a.gate_temp > 0) || ((a.x | a.w) & 15) || (a.logits & 3))
        return;
    // pad=0: original grid and last-arrival contract. pad=1/2: barrier-ordered pair.
    __shared__ unsigned last;
    if (a.pad == 1) {
        unsigned rows = M >= 8 ? 8 : 4;
        unsigned ng = (E + rows - 1) / rows;
        unsigned tile_m = blockIdx.x / ng, base = (blockIdx.x - tile_m * ng) * rows;
        // Odd tails alias the first valid row/token of the tile; never publish them.
        if (tile_m >= (M <= 4 ? M : (M + 1) / 2)) return;
        if (M <= 4)
            tile<1, 1>(a, tile_m, base + wave, lane);
        else if (M < 8)
            tile<2, 1>(a, tile_m * 2, base + wave, lane);
        else
            tile<2, 2>(a, tile_m * 2, base + wave * 2, lane);
        return;
    }
    if (!a.pad) {
        if (groups != (E + 3) / 4) return;
        if (M <= 2)
            tile<2, 1>(a, 0, blockIdx.x * 4 + wave, lane);
        else if (M == 3)
            tile<3, 1>(a, 0, blockIdx.x * 4 + wave, lane);
        else
            bundled(a, blockIdx.x * 4 + wave, lane);
        __threadfence();
        __syncthreads();
        if (!tid)
            last = __hip_atomic_fetch_add((Global<unsigned>)a.count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                   groups - 1;
        __syncthreads();
        if (!__builtin_amdgcn_readfirstlane(last)) return;
        __threadfence();
    } else if (a.pad != 2 || groups != M)
        return;
    __shared__ unsigned winners[72];
    __shared__ unsigned ord[1024];
    __shared__ float raw[1024];
    unsigned step = E <= 256 ? 4 : 2;
    unsigned pitch = E <= 256 ? 256 : 512;
    unsigned finish = a.pad ? blockIdx.x + 1 : M;
    for (unsigned start = a.pad ? blockIdx.x : 0; start < finish; start += step) {
        unsigned tokens = a.pad ? 1u : min(step, M - start);
        for (unsigned i = tid; i < tokens * pitch; i += 256) {
            unsigned t = i / pitch, e = i % pitch;
            unsigned key = 0;
            if (e < E) {
                float logit = ld_l2_f32((Global<const float>)a.logits + size_t(start + t) * a.logits_stride + e);
                float b = ((Global<const float>)a.bias)[e];
                float s = vj_rtr::sqrtsoftplus(logit / a.gate_temp);
                raw[i] = s;
                key = vj_rtr::make_key(s + b, e) >> 32;
            }
            ord[i] = key;
        }
        __syncthreads();
        if (wave < tokens) elect(a, start + wave, lane, ord + wave * pitch, raw + wave * pitch, winners);
        __syncthreads();
    }
    if (groups_out && a.slot_stride == 6) {
        if (a.pad == 2) {
            // One selector per token. Publish IDs before arrival, never spin.
            // Only the last WG needs to gather the other selectors' results.
            __threadfence();
            __syncthreads();
            if (!tid)
                last = __hip_atomic_fetch_add((Global<unsigned>)a.count, 1u, __ATOMIC_ACQ_REL,
                                              __HIP_MEMORY_SCOPE_AGENT) == M - 1;
            __syncthreads();
            if (!__builtin_amdgcn_readfirstlane(last)) return;
            __threadfence();
            if (tid < M * 6) winners[tid] = __builtin_nontemporal_load((Global<const unsigned>)a.ids + tid);
            __syncthreads();
        }
        if (tid < M * 6)
            fitq_verify::router_group(winners, tid, M, E, (Global<fitq_verify::Group>)groups_out + tid);
    } else if (a.pad) return;
    if (!tid) __hip_atomic_store((Global<unsigned>)a.count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ __launch_bounds__(256,
                                        6) void vj_ds41_verify_router_onepass_m12(const vjds41verifyonepass::WideArgs a) {
    route_tiled(a.route, a.groups_out);
    __builtin_amdgcn_s_waitcnt(0);
}
