// SPDX-License-Identifier: AGPL-3.0-only
// Verify wo_b (W4A4) + attention exchange + hc_post + next hc_pre (mix, Sinkhorn, collapse, RMS) in one launch.
// Same arguments as vj_ds41_verify_wob_moe. 59 workgroups x 1024 threads, one per CU, 88 output columns each:
//   the whole activation is staged once, so the weight stream runs without workgroup barriers, four blocks in flight;
//   one counter in card memory (one add per workgroup) replaces the packet barrier;
//   the 24 mix rows, the square sum and the collapse of a token stay on neighbouring workgroups.
#define VJ_WAR6_BODY_ONLY
#include "vj_ds41_verify_wob_ar_v6.hip"
#include "vj_ds41_verify_wob_moe.hpp"
#define VJ_HC_HELPERS_ONLY
#define VJ_HC_COMBINED
#include "vj_ds41_verify_hc_split_m.hip"
#ifdef VJ_WB_ROUTE // the MoE entry as well: router, expert groups, routed activation frame, packed shared activation
#include "vj_ds41_verify_wob59.hpp"
#define VJ_DS41_ROUTER_DPP_BODY_ONLY 1
#include "vj_ds41_router_dpp.hip"
#undef VJ_DS41_ROUTER_DPP_BODY_ONLY
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_act_bridge.hip"
#include "vj_ds41_router_groups.hpp"
#endif
#ifndef VJ_WM_M
#define VJ_WM_M 6
#endif
#ifndef VJ_WB_DEPTH
#define VJ_WB_DEPTH 4
#endif
#if defined(__HIP_DEVICE_COMPILE__)
namespace vjw59 {
using namespace vjsol;
namespace v5 = vjds41split::v5;
namespace bar = vegajet::bar0;
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
constexpr unsigned W = 59, R = 88, Dim = 5120, kCount = 100, kTok = 104, kRow = 112, kDone = 113, kSel = 114; // words of the sync area behind wob_moe's
#define WB_DEV __device__ __forceinline__
template <unsigned T> struct alignas(16) Lds {
    union {
        struct { uint4 lo[T][128], hi[1][1]; float sc[T][128]; } q;
        struct { float red[4][8], inv[4]; } p;
    };
    float y[T][R];
    v5::Weights mix[4 * T];
    unsigned ok, bad;
};
// Adds this workgroup to the counter and waits until all 59 have come this far. Leader only.
WB_DEV bool all_here(uint64_t count, uint64_t status) {
    const unsigned old = __hip_atomic_fetch_add(vjg<unsigned>(count), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), target = (old / W + 1) * W;
    const uint64_t t0 = vegajet::vmar::ar_clock();
    while (int(bar::load_poll_word<true>(count) - target) < 0)
        if (vegajet::vmar::ar_clock() - t0 >= bar::kTimeoutTicks) { v5_abort(status); return false; }
    return !bar::load_poll_word<true>(status);
}
#ifdef VJ_WB_ROUTE
WB_DEV float mx32(float v) {
    v = fmaxf(v, xor32<16>(v)); v = fmaxf(v, xor32<8>(v)); v = fmaxf(v, xor32<4>(v)); v = fmaxf(v, xor32<2>(v)); return fmaxf(v, xor32<1>(v));
}
WB_DEV float dot8(U4 w, F4 x, F4 y, float s) { // reference order: eight BF16 weights, one FMA chain
    s = fmaf(__uint_as_float(w[0] << 16), x[0], s); s = fmaf(__uint_as_float(w[0] & 0xffff0000u), x[1], s);
    s = fmaf(__uint_as_float(w[1] << 16), x[2], s); s = fmaf(__uint_as_float(w[1] & 0xffff0000u), x[3], s);
    s = fmaf(__uint_as_float(w[2] << 16), y[0], s); s = fmaf(__uint_as_float(w[2] & 0xffff0000u), y[1], s);
    s = fmaf(__uint_as_float(w[3] << 16), y[2], s); return fmaf(__uint_as_float(w[3] & 0xffff0000u), y[3], s);
}
template <unsigned T, class Sink> WB_DEV void route(const RouteArgs& a, unsigned wave, unsigned M, Sink sink) {
    const unsigned wg = blockIdx.x, E = a.experts, lane = threadIdx.x & 63;
    const uint64_t sy = VJ_W59_AT(a, a.ar.scratch, sync), logits = VJ_W59_AT(a, a.y, logits), ids = VJ_W59_AT(a, a.y, ids);
    const unsigned P = (M + 1) / 2, jobs = E * P, free = (W - M) / P; // two tokens per wave, one token pair per workgroup
    __shared__ union { fitq_act::Scratch frame; struct { unsigned ord[kExperts]; float raw[kExperts]; } sel; unsigned ids[6 * T]; } u;
    __shared__ unsigned last;
    if (wg < M) {
        if (wave < 8) fitq_act::bridge<8, 5>({a.y + wg * 20480ull, a.signs, a.frame + wg * 5136ull, 5120, 0}, u.frame);
        else { __syncthreads(); __syncthreads(); }
    } else if (wave < 8) {
        const unsigned p = (wg - M) % P, n = (wg - M) / P;
        const auto ws = tb_make_srd(a.ar.partial), xs = tb_make_srd(a.y + p * 40960ull);
        const unsigned second = p * 2 + 1 < M ? 20480u : 0u;
        if (n < free) {
#pragma nounroll
            for (unsigned r = n + free * wave; r < E; r += free * 8) {
                float s0 = 0.f, s1 = 0.f;
                const unsigned ro = r * 10240;
                const auto x4 = [&](unsigned c, unsigned o) { return __builtin_bit_cast(F4, __builtin_amdgcn_raw_buffer_load_b128(xs, lane * 32 + (o & 16), c * 2048 + (o & ~16u), 0)); };
                const auto w4 = [&](unsigned c) { return __builtin_bit_cast(U4, __builtin_amdgcn_raw_buffer_load_b128(ws, lane * 16, ro + c * 1024, 3)); };
                U4 w = w4(0), next{};
#pragma nounroll
                for (unsigned c = 0; c < 10; ++c) { // next weight block is on its way while this one is used
                    if (c < 9) next = w4(c + 1);
                    const F4 a0 = x4(c, 0), a1 = x4(c, 16), b0 = x4(c, second), b1 = x4(c, second + 16);
                    __builtin_amdgcn_sched_barrier(0);
                    s0 = dot8(w, a0, a1, s0);
                    s1 = dot8(w, b0, b1, s1);
                    w = next;
                }
#pragma unroll
                for (unsigned k = 32; k; k >>= 1) { s0 += __shfl_xor(s0, k, 64); s1 += __shfl_xor(s1, k, 64); }
                if (!lane) {
                    const auto o = vjg<float>(logits) + size_t(2 * p) * a.logits_stride + r;
                    __builtin_nontemporal_store(s0, o);
                    if (second) __builtin_nontemporal_store(s1, o + a.logits_stride);
                }
                bar::drain_own_stores();
                if (!lane) {
                    __threadfence();
                    if (atomicInc(vjg<unsigned>(sy) + kRow, jobs - 1) == jobs - 1) bar::store_nt4(sy + 4 * kDone, a.ar.epoch);
                }
            }
        }
    }
    if (wave >= 8 && wave < 15) {
        const unsigned l = lane & 31;
#pragma nounroll
        for (unsigned b = (wg * 7 + wave - 8) * 2 + (lane >> 5); b < M * 160; b += W * 14) {
            const float x = vjgc<float>(a.y)[b * 32 + l], mx = mx32(fabsf(x)), inv = mx > 0.f ? 127.f / mx : 0.f;
            int q = __float2int_rn(x * inv);
            q = q > 127 ? 127 : q < -127 ? -127 : q;
            int sum = q;
            sum += xor32<16>(sum); sum += xor32<8>(sum); sum += xor32<4>(sum); sum += xor32<2>(sum); sum += xor32<1>(sum);
            const uint64_t work = VJ_W59_AT(a, a.frame, work);
            vjg<int8_t>(work)[b * 32 + 4 * (2 * (l >> 3) + (l & 1)) + ((l >> 1) & 3)] = int8_t(q);
            if (!l) vjg<uint2>(work + fitq_verify::w4_meta)[b] = make_uint2(__float_as_uint(mx * (1.f / 127.f)), unsigned(sum));
        }
    }
    if (wave == 15) sink();
    // select: token 58 - wg
    const unsigned m = W - 1 - wg;
    if (m >= M) return;
    __syncthreads();
    const unsigned tid = wave * 64 + lane;
    if (!tid) {
        const uint64_t t0 = vegajet::vmar::ar_clock();
        last = 1;
        while (bar::load_poll_word<true>(sy + 4 * kDone) != a.ar.epoch)
            if (vegajet::vmar::ar_clock() - t0 >= bar::kTimeoutTicks) { v5_abort(a.ar.status); last = 0; break; }
        __threadfence();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (!last) return;
    if (tid < kExperts) {
        unsigned key = 0;
        if (tid < E) {
            const float z = __builtin_nontemporal_load(vjgc<float>(logits) + size_t(m) * a.logits_stride + tid), b = vjgc<float>(VJ_W59_AT(a, a.ar.partial, bias))[tid];
            const float s = vj_rtr::sqrtsoftplus(z / a.gate_temp);
            u.sel.raw[tid] = s;
            key = vj_rtr::make_key(s + b, tid) >> 32;
        }
        u.sel.ord[tid] = key;
    }
    __syncthreads();
    if (!wave) { // vj_ds41_verify_router_tiled.hip elect(), at most 384 experts
        unsigned key[6], live = 0, id = 0;
        const unsigned base = lane * 6;
#pragma unroll
        for (unsigned j = 0; j < 6; ++j) { const bool v = base + j < E; key[j] = u.sel.ord[base + j]; if (v) live |= 1u << j; }
#pragma nounroll
        for (unsigned k = 0; k < 6; ++k) {
            unsigned best = 0, eq = 0;
#pragma unroll
            for (unsigned j = 0; j < 6; ++j) best = max(best, key[j]);
            const unsigned win = __ockl_wfred_max_u32(best), owner = __ffsll(__ballot(best == win && live)) - 1;
#pragma unroll
            for (unsigned j = 0; j < 6; ++j) if (key[j] == win) eq |= 1u << j;
            const unsigned pos = __ffs(eq & live) - 1, pick = __shfl(base + pos, owner, 64);
            if (lane == k) id = pick;
            if (lane == owner) {
                live &= ~(1u << pos);
#pragma unroll
                for (unsigned j = 0; j < 6; ++j) if (pos == j) key[j] = 0;
            }
        }
        const float s = u.sel.raw[id];
        float sum = 0;
#pragma unroll
        for (unsigned j = 0; j < 6; ++j) sum += __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(s), j));
        if (lane < 6) {
            __builtin_nontemporal_store(int(id), vjg<int>(ids) + m * 6 + lane);
            __builtin_nontemporal_store((s / (sum + 1e-20f)) * a.route_scale, vjg<float>(VJ_W59_AT(a, a.y, weights)) + m * 6 + lane);
        }
        if (!lane && a.k_eff) __builtin_nontemporal_store(6, vjg<int>(VJ_W59_AT(a, a.y, k_eff)) + m);
        bar::drain_own_stores();
        if (!lane) { __threadfence(); last = atomicInc(vjg<unsigned>(sy) + kSel, M - 1) == M - 1; }
    }
    __syncthreads();
    if (!last) return;
    if (tid < 6 * M) u.ids[tid] = __builtin_nontemporal_load(vjgc<unsigned>(ids) + tid);
    __syncthreads();
    if (tid < 6 * M) fitq_verify::router_group(u.ids, tid, M, E, vjg<fitq_verify::Group>(VJ_W59_AT(a, a.frame, groups)) + tid);
}
#endif
template <unsigned T, class A> WB_DEV void run(const A& args) {
#ifdef VJ_WB_ROUTE
    const vjwmo::Args a = wob(args);
#else
    const vjwmo::Args& a = args;
#endif
    constexpr unsigned F = vjdensev3::kW4A4;
    const auto& ar = args.ar; // indexed: must stay in kernarg memory, a copy would live on the stack
    const unsigned M = ar.M, nb = a.cols / 32, wg = blockIdx.x;
    if (gridDim.x != W || blockDim.x != 1024 || M < 2 || M > T || nb > 128 || (nb & 7) || !ar.epoch) return;
    __builtin_assume(M >= 2 && M <= T);
    __shared__ Lds<T> s;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned r0 = wg * R, rows = r0 + R <= Dim ? R : Dim - r0;
    // 1. activation of all tokens to LDS
    {
        const unsigned tid = vjwar6::tid_of(wave);
        const auto x = tb_make_srd(a.x);
        if (T <= 4 && a.flags == vjdensev3::kFuseQ) {
#pragma nounroll
            for (unsigned j = tid; j < M * nb * 8; j += 1024) {
                const unsigned blk = j / 8, m = blk / nb, b = blk - m * nb;
                vjdensev3::quantize_stage<T, F>(s.q, tb_ld128_cached(x, m * a.stride + b * 128 + (j & 7) * 16), m, b, j & 7);
            }
        } else if (tid < M * nb) {
            const unsigned m = tid / nb, b = tid - m * nb;
            const uint4 v = tb_ld128_cached(x, m * a.stride + b * 16);
            const unsigned c = tb_ld32_cached(tb_make_srd(a.xs), m * a.scale_stride + b * 8);
            s.q.lo[m][b] = v; s.q.sc[m][b] = tb_u2f(c);
        }
        const unsigned mk = tid - 960;
        if (mk < 4 * M) s.mix[mk] = v5::weights(vjgc<float>(ar.comb), vjgc<float>(ar.post), mk);
        if (!tid) s.ok = 1;
    }
    // 2. rows: eight lanes per row, blocks lane, lane+8, ... in order
    {
        const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
        const unsigned tid = vjwar6::tid_of(wave), row = tid / 8, lane = tid & 7;
        constexpr unsigned N = VJ_WB_DEPTH;
        TrunkBlock q[N];
        float acc[T]{};
        const bool on = wave < R / 8 && row < rows;
        const unsigned at = __umul24(r0 + row, nb) + lane;
        if (on) {
#pragma unroll
            for (unsigned i = 0; i < N; ++i) q[i] = tb_fetch<F>(w, ws, at * 16, at * 2, i * 8);
        }
        __syncthreads();
        if (on) {
#pragma nounroll
            for (unsigned b = 0; b < nb; b += 8) {
                const float scale = tb_f16(q[0].scale);
                const uint4 v = q[0].lo;
#pragma unroll
                for (unsigned i = 1; i < N; ++i) q[i - 1] = q[i];
                if (b + 8 * N < nb) q[N - 1] = tb_fetch<F>(w, ws, at * 16, at * 2, b + 8 * N);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (unsigned m = 0; m < T; ++m) if (m < M) {
                    const uint4 x = s.q.lo[m][b + lane];
                    int d = tb_dot8(v.x, x.x, 0);
                    d = tb_dot8(v.y, x.y, d); d = tb_dot8(v.z, x.z, d); d = tb_dot8(v.w, x.w, d);
                    acc[m] = fmaf(float(d), scale * s.q.sc[m][b + lane], acc[m]);
                    asm volatile("" : "+v"(acc[m]));
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
#pragma unroll
            for (unsigned m = 0; m < T; ++m) if (m < M) {
                float y = acc[m];
                y += vjdensev3::tb_swz32<0x101F>(y);
                y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0x4e, 15, 15, false));
                y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0xb1, 15, 15, false));
                if (!lane) s.y[m][row] = y;
            }
        }
    }
    __syncthreads();
    const unsigned tid = vjwar6::tid_of(wave);
    // 3. exchange: eight columns of one token per lane
    {
        const unsigned m = tid / (R / 8), c = (tid % (R / 8)) * 8;
        if (m < M && c < rows) {
            const float* y = &s.y[m][c];
            const v5::U4 v = v5::pack(v5::F4{y[0], y[1], y[2], y[3]}, v5::F4{y[4], y[5], y[6], y[7]});
            const unsigned i = v5::wire(M, ar.epoch, ar.me, m * Dim + r0 + c) / 8;
#pragma unroll
            for (unsigned p = 0; p < 3; ++p) __builtin_nontemporal_store(v, vjg<v5::U4>(ar.peer_rx[p]) + i);
        }
    }
    const bool got = v5_publish_wait<false>(ar, wg, tid, &s.ok);
    if (got) {
        const unsigned m = tid / (R / 4), c = (tid % (R / 4)) * 4;
        if (m < M && c < rows) {
            const unsigned e = m * Dim + r0 + c, pitch = M * 1280;
            const auto rx = vjgc<v5::U2>(ar.rx) + v5::wire(M, ar.epoch, 0, e) / 4;
            const v5::U2 x = v5::load_nt(rx), y = v5::load_nt(rx + pitch), z = v5::load_nt(rx + 2 * pitch);
            auto h = vjg<v5::F4>(ar.hc) + (e + 3 * m * Dim) / 4;
            const v5::F4 q0 = __builtin_nontemporal_load(h), q1 = __builtin_nontemporal_load(h + 1280), q2 = __builtin_nontemporal_load(h + 2560), q3 = __builtin_nontemporal_load(h + 3840);
            const v5::F4 f = v5::reduce_t<false>(x, y, z);
#pragma nounroll
            for (unsigned k = 0; k < 4; ++k) h[k * 1280] = v5::update_t<false>(s.mix[4 * m + k], f, q0, q1, q2, q3);
        }
    }
    bar::drain_own_stores();
    __syncthreads();
    // 4. every workgroup's columns are in place
    const unsigned g = wave >> 2, t = tid & 255;
    const unsigned per = W / M, n = (26 + per - 1) / per, m = wg / per, job = g * per + (wg - m * per); // 24 rows, squares, collapse
    const bool live = m < M && g < n && job < 26;
    const auto sync = vjg<unsigned>(a.sync);
    if (!tid) {
        s.ok = all_here(a.sync + 4 * kCount, ar.status);
        __threadfence(); // drop this CU's old copies of hc
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (!s.ok) return;
    const auto row = vjg<sp::RowScratch>(ar.scratch + offsetof(sp::Scratch, row)) + (m < M ? m : 0);
    const auto h = vjgc<float>(ar.hc) + (m < M ? m : 0) * H + t * 4;
    __shared__ unsigned won;
    if (live && job < 25) {
        const bool sq = job == 24;
        // wave-uniform bases, one address register
        const uint64_t hb = ar.hc + uint64_t(m) * H * 4, wb = sq ? hb : a.fn + uint64_t(job) * H * 4;
        const auto hs = tb_make_srd(hb), ws = tb_make_srd(wb);
        const auto ld = [&](TrunkSrd r, unsigned o) { return __builtin_bit_cast(F4, __builtin_amdgcn_raw_buffer_load_b128(r, t * 16, o, 0)); };
        F4 d{};
#pragma nounroll
        for (unsigned i = 0; i < H; i += 4096) {
            F4 x[4], v[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) { x[k] = ld(hs, (i + 1024 * k) * 4); v[k] = ld(ws, (i + 1024 * k) * 4); }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) d[j] = fmaf(x[k][j], v[k][j], d[j]);
        }
        float x = (d[0] + d[1]) + (d[2] + d[3]);
        x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
        if (!(t & 31)) s.p.red[g][t / 32] = x;
    }
    F4 raw[5];
    if (live && job == 25) {
        const F4 p = load4(vjgc<float>(a.pre_in) + m * 4);
        F4 q{};
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            raw[i] = collapse4(p, h + 1024 * i);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) q[j] = fmaf(raw[i][j], raw[i][j], q[j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        float x = (q[0] + q[1]) + (q[2] + q[3]);
        x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
        if (!(t & 31)) s.p.red[g][t / 32] = x;
    }
    __syncthreads();
    if (live && !t) {
        const float* r = s.p.red[g];
        const float v = mg::ordered8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        if (job < 24) row->dot[job] = v;
        else if (job == 24) row->x2 = v;
        else s.p.inv[g] = 1.f / sqrtf(v / Dim + a.norm_eps);
    }
    __syncthreads();
    if (live && job == 25) {
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            const unsigned c = t * 4 + i * 1024;
            F4 z = raw[i] * s.p.inv[g];
            if (a.gamma) z *= load4(vjgc<float>(a.gamma) + c);
            *reinterpret_cast<VJG<F4>>(vjg<float>(a.y) + m * Dim + c) = z;
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    // last workgroup of a token runs its Sinkhorn
#ifndef VJ_WB_ROUTE
    if (m >= M) return;
#else
    bar::drain_own_stores();
    __syncthreads();
#endif
    if (!tid) {
        __threadfence();
        won = m < M && atomicInc(sync + kTok + m, per - 1) == per - 1;
#ifdef VJ_WB_ROUTE
        s.ok = all_here(a.sync + 4 * kCount, ar.status);
#endif
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
#ifndef VJ_WB_ROUTE
    if (won && tid < 32) { __threadfence(); sinkhorn(a.hc(), row, m, tid); }
#else
    if (s.ok) route<T>(args, wave, M, [&] { if (won && (tid & 63) < 32) { __threadfence(); sinkhorn(a.hc(), row, m, tid & 63); } });
#endif
}
#undef WB_DEV
} // namespace vjw59
#endif
#ifdef VJ_WB_ROUTE
#define WB_NAME_(M) vj_ds41_verify_wob59r_m##M
#define WB_ARGS vjw59::RouteArgs
#else
#define WB_NAME_(M) vj_ds41_verify_wob59_m##M
#define WB_ARGS vjwmo::Args
#endif
#define WB_NAME(M) WB_NAME_(M)
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48)))
void WB_NAME(VJ_WM_M)(const WB_ARGS a) {
#if defined(__HIP_DEVICE_COMPILE__)
    vjw59::run<VJ_WM_M>(a);
    __builtin_amdgcn_s_waitcnt(0);
#endif
}
