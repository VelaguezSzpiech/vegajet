// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_HEAD_NO_KERNEL
#define VJ_DS41_HEAD_INLINE_BARRIER
#include "ops/kernels/vj_ds41_head.hip"
#include "ops/kernels/vj_ds41_head_batch.hpp"

namespace {
namespace h = vjds41head;
namespace b = vjds41headbatch;
namespace bar = vegajet::bar0;
using U4 = uint32_t __attribute__((ext_vector_type(4)));
using U2 = uint32_t __attribute__((ext_vector_type(2)));
template <typename T> using Global = T __attribute__((address_space(1)))*;
constexpr uint32_t kBlocks = b::kMaxDim / 32;
__device__ __forceinline__ uint32_t tid_now() {
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}

#if defined(VJ_DS41_HEAD_BATCH_M4)
extern "C" __global__ __launch_bounds__(b::kThreads)
void vj_ds41_head_batch_prep(const b::PrepArgs a) {
    const uint32_t tid = threadIdx.x, sub = tid & 31u, hw = tid >> 5, lane = tid & 63u;
    const auto x = reinterpret_cast<h::GPCF>(a.x) + blockIdx.x * a.dim;
    const auto gamma = reinterpret_cast<h::GPCF>(a.gamma);
    const uint32_t nb = a.dim >> 5;
    __shared__ U4 q[2 * kBlocks];
    __shared__ U2 meta[kBlocks];
    __shared__ float rms_inv;
    if (tid < 64u) {
        float ss = 0.0f;
        for (uint32_t c = lane; c < a.dim; c += 64u) {
            const float v = x[c];
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(h::wave_sum64(ss) / static_cast<float>(a.dim) + a.eps);
        if (!tid) rms_inv = inv;
    }
    __syncthreads();
    const float inv = rms_inv;
    for (uint32_t k = hw; k < nb; k += 8u) {
        const uint32_t c = k * 32u + sub;
        float v = x[c] * inv;
        if (gamma) v *= gamma[c];
        const float mx = h::warp32_max(fabsf(v));
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        int32_t code = __float2int_rn(v * id);
        code = code > 127 ? 127 : (code < -127 ? -127 : code);
        const uint32_t b0 = static_cast<uint8_t>(code);
        const uint32_t b1 = __shfl_down(b0, 1, 32), b2 = __shfl_down(b0, 2, 32), b3 = __shfl_down(b0, 3, 32);
        if ((sub & 3u) == 0u)
            reinterpret_cast<uint32_t*>(q)[k * 8u + sub / 4u] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        int32_t sum = code;
        #pragma unroll
        for (int mask = 16; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
        if (!sub) meta[k] = {h::as_u32(d), static_cast<uint32_t>(sum * 8)};
    }
    __syncthreads();
    if (tid < nb) {
        const uint64_t dst = a.activation + blockIdx.x * (kBlocks * b::kActivationBlockBytes);
        auto qq = reinterpret_cast<Global<U4>>(dst);
        const auto md = reinterpret_cast<Global<U2>>(dst + b::kMaxDim);
        qq[tid * 2u] = __builtin_bit_cast(U4, h::perm_x16_for_w4(__builtin_bit_cast(uint4, q[tid * 2u])));
        qq[tid * 2u + 1u] = __builtin_bit_cast(U4, h::perm_x16_for_w4(__builtin_bit_cast(uint4, q[tid * 2u + 1u])));
        md[tid] = meta[tid];
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#endif

__device__ __forceinline__ void merge_halfwave(b::Pair& best) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        const float v = __shfl_xor(best.value, mask, 32);
        const uint32_t i = __shfl_xor(best.index, mask, 32);
        h::head_merge(best.value, best.index, v, i);
    }
}

template<unsigned Cap>
__device__ __forceinline__ bool exchange(const b::Args& a, b::Pair& pair) {
    const auto& d = a.head;
    const uint32_t token = threadIdx.x, tp = d.tp_n;
    __shared__ uint32_t ready;
    if (token < a.M) {
        const uint32_t off = b::peer_offset(d.epoch, tp, d.me, token, Cap);
        for (uint32_t r = 0; r < tp; ++r) {
            bar::store_nt4(d.peer_pair[r] + off, h::as_u32(pair.value));
            bar::store_nt4(d.peer_pair[r] + off + 4u, pair.index);
        }
    }
    bar::drain_own_stores();
    __syncthreads();
    if (!token) {
        __threadfence_system();
        for (uint32_t r = 0; r < tp; ++r) bar::store_nt4(d.peer_flag[r] + 4u * d.me, d.epoch);
        bar::drain_own_stores();
        const uint64_t t0 = vegajet::vmar::ar_clock();
        bool ok = true;
        for (uint32_t r = 0; r < tp && ok; ++r) {
            const uint64_t addr = d.peer_flag[d.me] + 4u * r;
            #pragma nounroll
            for (uint32_t spin = 0;; ++spin) {
                const uint32_t flag = bar::load_poll_word<true>(addr);
                if (bar::epoch_reached(flag, d.epoch)) break;
                if (vegajet::vmar::ar_clock() - t0 >= h::kTimeoutTicks ||
                    ((spin & 63u) == 63u && h::abort_requested(d.status))) {
                    h::note_timeout(d.status, vegajet::vmar::kSiteHeadPeer, r, d.epoch, flag);
                    ok = false;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __threadfence_system();
        ready = ok;
    }
    __syncthreads();
    if (!ready) return false;
    if (token < a.M) {
        pair = {-INFINITY, UINT32_MAX};
        for (uint32_t r = 0; r < tp; ++r) {
            const uint64_t addr = d.peer_pair[d.me] + b::peer_offset(d.epoch, tp, r, token, Cap);
            const auto payload = __builtin_nontemporal_load(reinterpret_cast<Global<const U2>>(addr));
            h::head_merge(pair.value, pair.index, h::as_f32(payload[0]), payload[1]);
        }
    }
    return true;
}

template <uint32_t Cap, uint32_t Cached>
__device__ __forceinline__ void head_batch(const b::Args& a) {
    const auto& d = a.head;
    const uint32_t tid = threadIdx.x, sub = tid & 31u, hw = tid >> 5;
    const uint32_t wg = blockIdx.x, nwg = gridDim.x, nb = d.dim >> 5;
    __shared__ U4 q[Cap][2 * Cached];
    // Leave the twelfth metadata row in L1 to stay below the LDS cliff.
    constexpr unsigned MetaRows = Cap == 12 ? 11 : Cap;
    __shared__ U2 meta[MetaRows][Cached];
    __shared__ b::Pair winners[Cap][8];
    if constexpr (Cap == 6u || Cap == 12u) {
        if (!sub) {
            #pragma unroll
            for (uint32_t m = 0; m < Cap; ++m) winners[m][hw] = {-INFINITY, UINT32_MAX};
        }
        const h::SRD w = h::make_srd(d.w), s = h::make_srd(d.ws);
        // All eight output rows share 384 activation blocks in LDS:
        // 6 x 64 or 12 x 32. Keep K chunks aligned to the half-wave.
        static_assert(Cap * Cached == 384 && Cached % 32 == 0);
        const uint32_t M = a.M, rstep = nwg * 8u;
        const uint32_t nb = d.dim >> 5, wrow = d.dim >> 1, srow = nb << 1;
        const uint32_t last = d.rows - 1u;
        for (uint32_t base = wg * 8u; base < d.rows; base += rstep) {
            float acc[Cap]{};
            // Derive row addresses at use on M12, not live across LDS fills.
            for (uint32_t k0 = 0; k0 < nb; k0 += Cached) {
                const uint32_t cn = nb - k0 < Cached ? nb - k0 : Cached;
                {
                    const uint32_t ts = tid_now(), hs = ts >> 5u, ss = ts & 31u;
                    for (uint32_t t = hs; t < M; t += 8u) {
                        const uint64_t src = a.activation + t * (kBlocks * b::kActivationBlockBytes);
                        const auto qq = reinterpret_cast<Global<const U4>>(src);
                        const auto md = reinterpret_cast<Global<const U2>>(src + b::kMaxDim);
                        for (uint32_t j = ss; j < cn; j += 32u) {
                            const uint32_t g = k0 + j;
                            q[t][j] = qq[2u * g];
                            q[t][Cached + j] = qq[2u * g + 1u];
                            if (t < MetaRows) meta[t][j] = md[g];
                        }
                        if constexpr (Cap <= 8) break;
                    }
                }
                __syncthreads();
#pragma unroll 1
                for (uint32_t kk = Cap == 12 ? tid_now() & 31u : sub; kk < cn; kk += 32u) {
                    const uint32_t g = k0 + kk;
                    const uint32_t r0 = base + (Cap == 12 ? tid_now() >> 5 : hw);
                    if (Cap == 12 && r0 >= d.rows) continue;
                    const uint32_t rr = r0 < d.rows ? r0 : last;
                    const uint32_t wr0 = h::umul24(rr, wrow), sr0 = h::umul24(rr, srow);
                    const uint4 w0 = h::ld128_stream(w, wr0 + (g << 4u));
                    const float sw0 = h::h2f(h::ld16_stream(s, sr0 + (g << 1u)));
#pragma nounroll
                    for (uint32_t m = 0; m < M; ++m) {
                        const uint4 lo = __builtin_bit_cast(uint4, q[m][kk]);
                        const uint4 hi = __builtin_bit_cast(uint4, q[m][Cached + kk]);
                        const U2 md = m < MetaRows ? meta[m][kk] :
                            reinterpret_cast<Global<const U2>>(a.activation + MetaRows *
                                (kBlocks * b::kActivationBlockBytes) + b::kMaxDim)[g];
                        const int32_t d0 = h::w4_xor_dot_corr(w0, lo, hi, static_cast<int32_t>(md[1]));
                        acc[m] = fmaf(static_cast<float>(d0), sw0 * h::as_f32(md[0]), acc[m]);
                    }
                }
                __syncthreads();
            }
            const uint32_t wh = Cap == 12 ? tid_now() >> 5 : hw;
            const uint32_t rr = base + wh < d.rows ? base + wh : last;
#pragma nounroll
            for (uint32_t m = 0; m < M; ++m) {
                const float score = h::warp32_sum(acc[m]);
                if (!sub && (Cap != 12 || base + wh < d.rows)) {
                    b::Pair cur = winners[m][wh];
                    h::head_merge(cur.value, cur.index, score, d.row0 + rr);
                    winners[m][wh] = cur;
                }
            }
        }
    } else {
    const uint32_t cache = nb < Cached ? nb : Cached;
    #pragma nounroll
    for (uint32_t m = 0; m < a.M; ++m) {
        if (tid < cache) {
            const uint64_t src = a.activation + m * (kBlocks * b::kActivationBlockBytes);
            const auto qq = reinterpret_cast<Global<const U4>>(src);
            q[m][2u * tid] = qq[2u * tid];
            q[m][2u * tid + 1u] = qq[2u * tid + 1u];
            meta[m][tid] = reinterpret_cast<Global<const U2>>(src + b::kMaxDim)[tid];
        }
    }
    __syncthreads();
    if (!sub) {
        #pragma unroll
        for (uint32_t m = 0; m < Cap; ++m) winners[m][hw] = {-INFINITY, UINT32_MAX};
    }
    const h::SRD w = h::make_srd(d.w), s = h::make_srd(d.ws);
    const uint32_t step = nwg * 8u;
    for (uint32_t r = wg * 8u + hw; r < d.rows; r += step) {
        float acc[Cap]{};
        const uint32_t wr = h::umul24(r, d.dim >> 1), sr = h::umul24(r, nb * 2u);
        #pragma nounroll
        for (uint32_t k = sub; k < nb; k += 32u) {
            const uint4 weight = h::ld128_stream(w, wr + k * 16u);
            const float scale = h::h2f(h::ld16_stream(s, sr + k * 2u));
            #pragma nounroll
            for (uint32_t m = 0; m < a.M; ++m) {
                U4 lo, hi;
                U2 md;
                if (k < Cached) {
                    lo = q[m][2u * k];
                    hi = q[m][2u * k + 1u];
                    md = meta[m][k];
                } else {
                    const uint64_t src = a.activation + m * (kBlocks * b::kActivationBlockBytes);
                    const auto qq = reinterpret_cast<Global<const U4>>(src);
                    lo = qq[2u * k];
                    hi = qq[2u * k + 1u];
                    md = reinterpret_cast<Global<const U2>>(src + b::kMaxDim)[k];
                }
                const int32_t dot = h::w4_xor_dot_corr(weight, __builtin_bit_cast(uint4, lo),
                                                       __builtin_bit_cast(uint4, hi), static_cast<int32_t>(md[1]));
                acc[m] = fmaf(static_cast<float>(dot), scale * h::as_f32(md[0]), acc[m]);
            }
        }
        #pragma unroll
        for (uint32_t m = 0; m < Cap; ++m) {
            const float score = h::warp32_sum(acc[m]);
            if (!sub) {
                b::Pair cur = winners[m][hw];
                h::head_merge(cur.value, cur.index, score, d.row0 + r);
                winners[m][hw] = cur;
            }
        }
    }
    }
    __syncthreads();
    if (tid < a.M) {
        b::Pair pair{-INFINITY, d.row0};
        #pragma unroll
        for (uint32_t k = 0; k < 8u; ++k)
            h::head_merge(pair.value, pair.index, winners[tid][k].value, winners[tid][k].index);
        auto part = reinterpret_cast<Global<U2>>(d.part);
        part[h::umul24(tid, nwg) + wg] = {h::as_u32(pair.value), pair.index};
    }
    h::head_grid_barrier(d.bar, nwg, d.epoch, d.status);
    if (wg || h::abort_requested(d.status)) return;

#ifdef VJ_VERIFY_M12
    const unsigned post = tid_now();
    for (unsigned m = post >> 5; m < a.M; m += 8) {
        const unsigned sub = post & 31u;
#else
    if (hw < a.M) {
        const unsigned m = hw;
#endif
        b::Pair pair{-INFINITY, d.row0};
        const auto part = reinterpret_cast<Global<const U2>>(d.part) + h::umul24(m, nwg);
        for (uint32_t i = sub; i < nwg; i += 32u) {
            const U2 p = __builtin_nontemporal_load(part + i);
            h::head_merge(pair.value, pair.index, h::as_f32(p[0]), p[1]);
        }
        merge_halfwave(pair);
        if (!sub) winners[m][0] = pair;
    }
    __syncthreads();
    b::Pair pair{};
    if (tid < a.M) pair = winners[tid][0];
    if (d.tp_n > 1u && !exchange<Cap>(a, pair)) return;
    if (tid < a.M) {
        const uint64_t dst = d.out_next + h::umul24(tid, a.out_stride);
        bar::store_nt4(dst, pair.index);
        bar::store_nt4(dst + b::kNextLogitOffset, h::as_u32(pair.value));
    }
}
} // namespace

#if defined(VJ_DS41_HEAD_BATCH_M4)
extern "C" __global__ __launch_bounds__(b::kThreads, 6)
void vj_ds41_head_batch_m4(const b::Args a) {
    head_batch<4, 64>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#elif defined(VJ_VERIFY_M12)
extern "C" __global__ __launch_bounds__(b::kThreads, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_head_batch_m12(const b::Args a) {
    if (a.M <= 12) head_batch<12, 32>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#else
extern "C" __global__ __launch_bounds__(b::kThreads, 4)
void vj_ds41_head_batch_m6(const b::Args a) {
    head_batch<6, 64>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#endif
