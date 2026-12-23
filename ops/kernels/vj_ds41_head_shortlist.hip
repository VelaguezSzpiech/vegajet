// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in fused FR-Spec shortlist LM head kernels (gfx906, Wave64, <= 40 VGPR).
// See ops/kernels/vj_ds41_head_shortlist.hpp for the ABI and integration contract.
#define VJ_DS41_HEAD_NO_KERNEL
#define VJ_DS41_HEAD_INLINE_BARRIER
#include "ops/kernels/vj_ds41_head.hip"
#include "ops/kernels/vj_ds41_head_batch.hpp"
#include "ops/kernels/vj_ds41_head_shortlist.hpp"

#if (defined(__HIP__) || defined(__HIPCC__)) && !defined(VJ_DS41_HEAD_CPU_EMU)

namespace {
namespace h = vjds41head;
namespace sl = vjds41headsl;
namespace bar = vegajet::bar0;
using U4 = uint32_t __attribute__((ext_vector_type(4)));
using U2 = uint32_t __attribute__((ext_vector_type(2)));
template <typename T> using Global = T __attribute__((address_space(1)))*;
constexpr uint32_t kBlocks = sl::kMaxDim / 32;

// b64-granular streaming loads (two 8-byte requests replace one 16-byte x4).
// All VMEM loads stay in the non-x4 class required by the strict-gate audit.
template <uint32_t Aux>
__device__ __forceinline__ uint2 ld64_stream(h::SRD r, uint32_t off) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, off, 0u, Aux));
}
template <uint32_t Aux>
__device__ __forceinline__ uint4 ld128_b64(h::SRD r, uint32_t off) {
    const uint2 a = ld64_stream<Aux>(r, off);
    __builtin_amdgcn_sched_barrier(0);
    const uint2 b = ld64_stream<Aux>(r, off + 8u);
    return make_uint4(a.x, a.y, b.x, b.y);
}

// Exchange the final per-token tropical winner across TP ranks.  Same
// ping-pong mailbox/flag protocol and peer_offset as the stock verify head.
template <uint32_t Cap>
__device__ __forceinline__ bool exchange_sl(const sl::BatchArgs& a, sl::Pair& pair) {
    const auto& d = a.head;
    const uint32_t token = threadIdx.x, tp = d.tp_n;
    __shared__ uint32_t ready;
    if (token < a.M) {
        const uint32_t off = vjds41headbatch::peer_offset(d.epoch, tp, d.me, token, Cap);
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
            const uint64_t addr = d.peer_pair[d.me] + vjds41headbatch::peer_offset(d.epoch, tp, r, token, Cap);
            const auto payload = __builtin_nontemporal_load(reinterpret_cast<Global<const U2>>(addr));
            h::head_merge(pair.value, pair.index, h::as_f32(payload[0]), payload[1]);
        }
    }
    return true;
}

// One fused RmsF32 -> Q8_1 (LDS) -> W4 GEMV -> local argmax -> BAR0 TP fold
// for one hidden row.  column: row_ids selects an active shortlist otherwise
// the contiguous full shard is streamed.
__device__ __forceinline__ void head_sl_single_body(const sl::SingleArgs& a) {
    __shared__ uint4 s_xlo[160];
    __shared__ uint4 s_xhi[160];
    __shared__ float s_xd[160];
    __shared__ int32_t s_xsum8[160];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];

    const auto& d = a.head;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t dim = d.dim, nb = dim >> 5;
    if (dim == 0u || (dim & 31u) != 0u || dim > 5120u || nb == 0u || !d.rows || !d.x || !d.w ||
        !d.ws || !d.part || !d.out_next || !d.bar || !d.status || d.tp_n == 0u || d.tp_n > 4u ||
        d.me >= d.tp_n || (a.flags & ~sl::kFlagsRowIds) || (a.row_ids && a.n_rows > d.rows) ||
        (!a.row_ids && a.n_rows && a.n_rows > d.rows)) {
        if (tid == 0u && d.status) atomicOr(reinterpret_cast<h::GPU>(d.status), 1u);
        return;
    }
    const uint32_t active = (a.row_ids && a.n_rows) ? a.n_rows : d.rows;
    if (active == 0u) {
        if (tid == 0u && d.status) atomicOr(reinterpret_cast<h::GPU>(d.status), 1u);
        return;
    }

    uint32_t seed_id = d.row0;
    if (a.row_ids) {
        uint32_t r0 = __builtin_nontemporal_load(reinterpret_cast<h::GPCU>(a.row_ids));
        if (r0 >= d.rows) r0 = 0u;
        seed_id = d.row0 + r0;
    }

    // ---- activation: VM RmsF32(hcur, output_norm.weight) -> canonical Q8_1 in LDS (exact stock order) ----
    const h::GPCF xp = reinterpret_cast<h::GPCF>(d.x);
    const h::GPCF gp = d.gamma ? reinterpret_cast<h::GPCF>(d.gamma) : nullptr;
    const uint32_t lane64 = tid & 63u;
    float ss = 0.0f;
    for (uint32_t c = lane64; c < dim; c += 64u) {
        const float xv = __builtin_nontemporal_load(xp + c);
        ss = fmaf(xv, xv, ss);
    }
    const float inv = rsqrtf(h::wave_sum64(ss) / static_cast<float>(dim) + d.eps);
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < dim) {
            const float xv = __builtin_nontemporal_load(xp + c);
            v = xv * inv;
            if (gp) v = v * gp[c];
        }
        const float mx = h::warp32_max(fabsf(v));
        const float ds = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
        int32_t code = __float2int_rn(v * id);
        code = code > 127 ? 127 : (code < -127 ? -127 : code);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(code)));
        const uint32_t b1 = __shfl_down(b0, 1, 32), b2 = __shfl_down(b0, 2, 32), b3 = __shfl_down(b0, 3, 32);
        if ((sub & 3u) == 0u) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t* base = reinterpret_cast<uint32_t*>(sub < 16u ? &s_xlo[b] : &s_xhi[b]);
            base[(sub & 15u) >> 2] = packed;
        }
        if (sub == 0u) s_xd[b] = ds;
        int32_t sm = code;
        sm += __shfl_xor(sm, 16, 32); sm += __shfl_xor(sm, 8, 32);
        sm += __shfl_xor(sm, 4, 32);  sm += __shfl_xor(sm, 2, 32);
        sm += __shfl_xor(sm, 1, 32);
        if (sub == 0u) s_xsum8[b] = sm << 3;
    }
    __syncthreads();
    for (uint32_t b = tid; b < nb; b += sl::kThreads) {
        s_xlo[b] = h::perm_x16_for_w4(s_xlo[b]);
        s_xhi[b] = h::perm_x16_for_w4(s_xhi[b]);
    }
    __syncthreads();

    // ---- persistent active-row stream: 2-deep pipelined b128 W4 + b16 scale loads ----
    const h::SRD sw = h::make_srd(d.w), ssc = h::make_srd(d.ws);
    const uint32_t wrow = dim >> 1, srow = nb << 1;
    const uint32_t rstep = nwg << 3;
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (uint32_t ai = (wg << 3) + hw; ai < active; ai += rstep) {
        uint32_t lr = ai;
        if (a.row_ids) {
            lr = __builtin_nontemporal_load(reinterpret_cast<h::GPCU>(a.row_ids) + ai);
            if (lr >= d.rows) lr = d.rows - 1u;
        }
        const uint32_t gid = d.row0 + lr;
        const uint32_t roff = h::umul24(lr, wrow), soff = h::umul24(lr, srow);
        float acc = 0.0f;
        uint32_t b = sub;
        uint4 wcur = make_uint4(0, 0, 0, 0);
        uint32_t qcur = 0u;
        if (b < nb) {
            wcur = ld128_b64<3u>(sw, roff + (b << 4u));
            qcur = h::ld16_stream(ssc, soff + (b << 1u));
        }
        for (; b < nb; b += 32u) {
            const uint32_t bn = b + 32u;
            const bool hn = bn < nb;
            uint4 wn = make_uint4(0, 0, 0, 0);
            uint32_t qn = 0u;
            if (hn) {
                wn = ld128_b64<3u>(sw, roff + (bn << 4u));
                qn = h::ld16_stream(ssc, soff + (bn << 1u));
            }
            const int32_t d0 = h::w4_xor_dot_corr(wcur, s_xlo[b], s_xhi[b], s_xsum8[b]);
            acc = fmaf(static_cast<float>(d0), h::h2f(qcur) * s_xd[b], acc);
            __builtin_amdgcn_sched_barrier(0);
            wcur = wn;
            qcur = qn;
        }
        acc = h::warp32_sum(acc);
        if (sub == 0u) h::head_merge(bv, bi, acc, gid);
    }

    // ---- per-work-group winner -> scratch -> grid barrier -> parallel fold ----
    if (sub == 0u) { s_bv[hw] = bv; s_bi[hw] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float wv;
        uint32_t wi;
        h::head_seed(wv, wi, seed_id);
        for (uint32_t k = 0u; k < 8u; ++k) h::head_merge(wv, wi, s_bv[k], s_bi[k]);
        reinterpret_cast<h::GPF>(d.part)[wg] = wv;
        reinterpret_cast<h::GPU>(d.part + static_cast<uint64_t>(nwg) * 4ull)[wg] = wi;
    }
    h::head_grid_barrier(d.bar, nwg, d.epoch, d.status);
    if (wg != 0u) return;

    float lv;
    uint32_t li;
    h::head_seed(lv, li, seed_id);
    {
        const h::GPCF pv = reinterpret_cast<h::GPCF>(d.part);
        const h::GPCU pi = reinterpret_cast<h::GPCU>(d.part + static_cast<uint64_t>(nwg) * 4ull);
        for (uint32_t i = tid; i < nwg; i += sl::kThreads) {
            const float cv = __builtin_nontemporal_load(pv + i);
            const uint32_t ci = __builtin_nontemporal_load(pi + i);
            h::head_merge(lv, li, cv, ci);
        }
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        const float ov = __shfl_xor(lv, static_cast<int>(off), 32);
        const uint32_t oi = __shfl_xor(li, static_cast<int>(off), 32);
        h::head_merge(lv, li, ov, oi);
    }
    if (sub == 0u) { s_bv[hw] = lv; s_bi[hw] = li; }
    __syncthreads();
    if (tid == 0u) {
        float gv;
        uint32_t gi;
        h::head_seed(gv, gi, seed_id);
        for (uint32_t k = 0u; k < 8u; ++k) h::head_merge(gv, gi, s_bv[k], s_bi[k]);
        if (d.tp_n > 1u) {
            const float local_v = gv;
            const uint32_t local_i = gi;
            h::publish_pair(d, local_v, local_i);
            if (!h::wait_and_fold(d, gv, gi)) {
                if (d.status) atomicOr(reinterpret_cast<h::GPU>(d.status), 2u);
                return;
            }
        }
        bar::store_nt4(d.out_next, gi);
        bar::store_nt4(d.out_next + 52ull, h::as_u32(gv));
        bar::drain_own_stores();
    }
}

template <uint32_t Base, uint32_t Count, uint32_t Cap, uint32_t GS>
__device__ __forceinline__ void sl_fill_group(const sl::BatchArgs& a, const uint32_t (&s_off)[Cap],
                                              h::SRD sact, uint32_t k0, uint32_t cn,
                                              U4 (&q)[GS][64], U2 (&meta)[GS][32]) {
    const uint32_t tid = threadIdx.x, hs = tid >> 5, ss = tid & 31u;
    uint32_t kz = k0;
    asm volatile("" : "+v"(kz));
    const uint32_t kbias = kz >> 30;
    for (uint32_t t = hs; t < Count; t += 8u) {
        const uint32_t mt = Base + t;
        const uint32_t base_tok = s_off[mt] + kbias;
        for (uint32_t j = ss; j < cn; j += 32u) {
            const uint32_t g = k0 + j;
            const uint32_t boff = base_tok + (g << 5u);
            const uint2 l0 = ld64_stream<0u>(sact, boff);
            __builtin_amdgcn_sched_barrier(0);
            const uint2 l1 = ld64_stream<0u>(sact, boff + 8u);
            q[t][j] = __builtin_bit_cast(U4, make_uint4(l0.x, l0.y, l1.x, l1.y));
            __builtin_amdgcn_sched_barrier(0);
            const uint2 h0 = ld64_stream<0u>(sact, boff + 16u);
            __builtin_amdgcn_sched_barrier(0);
            const uint2 h1 = ld64_stream<0u>(sact, boff + 24u);
            q[t][32u + j] = __builtin_bit_cast(U4, make_uint4(h0.x, h0.y, h1.x, h1.y));
            __builtin_amdgcn_sched_barrier(0);
            const uint2 m0 = ld64_stream<0u>(sact, base_tok + sl::kMaxDim + (g << 3u));
            meta[t][j] = __builtin_bit_cast(U2, make_uint2(m0.x, m0.y));
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <uint32_t Base, uint32_t Count, uint32_t Cap, uint32_t GS>
__device__ __forceinline__ void sl_dot_group(float (&acc)[Cap], const U4 (&q)[GS][64],
                                             const U2 (&meta)[GS][32], uint32_t sub,
                                             uint4 w0, float swv) {
    constexpr uint32_t mask4 = 0x0F0F0F0Fu;
    #pragma unroll
    for (uint32_t i = 0u; i < Count; ++i) {
        // Opaque zero keeps the weight nibble expansion local to this token:
        // only 4 expanded weight VGPRs are live at a time (peak VGPR <=48).
        uint32_t tz = i;
        asm volatile("" : "+v"(tz));
        const uint32_t z = tz >> 31;
        // Exact w4_xor_dot_corr operation order, but lo and hi are loaded
        // around a scheduler barrier so only one 16-byte plane is live.
        const uint4 lo = __builtin_bit_cast(uint4, q[i][sub]);
        uint32_t u = (w0.x + z) ^ 0x88888888u;
        int32_t d = h::dot4(u & mask4, lo.x, 0);
        d = h::dot4((u >> 4) & mask4, lo.y, d);
        u = (w0.y + z) ^ 0x88888888u;
        d = h::dot4(u & mask4, lo.z, d);
        d = h::dot4((u >> 4) & mask4, lo.w, d);
        __builtin_amdgcn_sched_barrier(0);
        const uint4 hi = __builtin_bit_cast(uint4, q[i][32u + sub]);
        u = (w0.z + z) ^ 0x88888888u;
        d = h::dot4(u & mask4, hi.x, d);
        d = h::dot4((u >> 4) & mask4, hi.y, d);
        u = (w0.w + z) ^ 0x88888888u;
        d = h::dot4(u & mask4, hi.z, d);
        d = h::dot4((u >> 4) & mask4, hi.w, d);
        __builtin_amdgcn_sched_barrier(0);
        const U2 md = meta[i][sub];
        d -= static_cast<int32_t>(md[1]);
        acc[Base + i] = fmaf(static_cast<float>(d), swv * h::as_f32(md[0]), acc[Base + i]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

// Multi-token verify head: shared activation LDS (GroupMax token slots are
// staged at a time, reusing the same register-resident W4 weight block across
// token groups), 8 halfwaves = 8 vocab rows per WG, grid capped at 240 WGs
// (4 WG/CU = 16 waves/CU on 60-CU MI50).  The inner dot is fully unrolled over
// Cap so accumulators stay in fixed VGPRs (no mux).  GroupMax<=6 keeps the
// per-WG LDS allocation below 8 KiB (<= 8192 B) for every Cap.
template <uint32_t Cap>
__device__ __forceinline__ void head_sl_batch_body(const sl::BatchArgs& a) {
    const auto& d = a.head;
    const uint32_t tid = threadIdx.x, sub = tid & 31u, hw = tid >> 5;
    const uint32_t wg = blockIdx.x, nwg = gridDim.x, nb = d.dim >> 5;
    constexpr uint32_t GS = Cap <= 4u ? Cap : 4u;
    constexpr uint32_t NG = (Cap + GS - 1u) / GS;
    __shared__ U4 q[GS][64];
    __shared__ U2 meta[GS][32];
    __shared__ sl::Pair winners[Cap][8];
    __shared__ uint32_t s_off[Cap];
    __shared__ uint32_t s_row[Cap > 6u ? 24u : 1u];

    if (d.dim == 0u || (d.dim & 31u) != 0u || d.dim > sl::kMaxDim || !d.rows || !d.w || !d.ws ||
        !d.part || !d.out_next || !d.bar || !d.status || !a.activation || a.M == 0u || a.M > sl::kMaxM ||
        (a.flags & ~sl::kFlagsRowIds) || (a.row_ids && a.n_rows > d.rows) ||
        (!a.row_ids && a.n_rows && a.n_rows > d.rows)) {
        if (tid == 0u && d.status) atomicOr(reinterpret_cast<h::GPU>(d.status), 1u);
        return;
    }
    const uint32_t M = a.M;
    const uint32_t active = (a.row_ids && a.n_rows) ? a.n_rows : d.rows;
    if (active == 0u) {
        if (tid == 0u && d.status) atomicOr(reinterpret_cast<h::GPU>(d.status), 1u);
        return;
    }
    uint32_t seed_id = d.row0;
    if (a.row_ids) {
        uint32_t r0 = __builtin_nontemporal_load(reinterpret_cast<h::GPCU>(a.row_ids));
        if (r0 >= d.rows) r0 = 0u;
        seed_id = d.row0 + r0;
    }

    if (tid < Cap) s_off[tid] = tid * (kBlocks * sl::kActivationBlockBytes);
    if (!sub) {
        #pragma unroll
        for (uint32_t m = 0; m < Cap; ++m) winners[m][hw] = {-INFINITY, UINT32_MAX};
    }
    __syncthreads();
    const h::SRD sw = h::make_srd(d.w), ssc = h::make_srd(d.ws), sact = h::make_srd(a.activation);
    const uint32_t wrow = d.dim >> 1, srow = nb << 1;
    const uint32_t last = d.rows - 1u;
    const uint32_t rstep = nwg << 3;
    for (uint32_t base = wg << 3; base < active; base += rstep) {
        const uint32_t ai = base + hw;
        uint32_t lr = 0;
        if (ai < active) {
            lr = a.row_ids ? __builtin_nontemporal_load(reinterpret_cast<h::GPCU>(a.row_ids) + ai) : ai;
            if (lr >= d.rows) lr = last;
        }
        uint32_t wr0 = 0u, sr0 = 0u, gid = d.row0 + lr;
        if constexpr (Cap > 6u) {
            if (sub == 0u) {
                s_row[hw] = h::umul24(lr, wrow);
                s_row[8u + hw] = h::umul24(lr, srow);
                s_row[16u + hw] = gid;
            }
            __syncthreads();
        } else {
            wr0 = h::umul24(lr, wrow);
            sr0 = h::umul24(lr, srow);
        }
        float acc[Cap];
        #pragma unroll
        for (uint32_t m = 0; m < Cap; ++m) acc[m] = 0.0f;
        for (uint32_t k0 = 0u; k0 < nb; k0 += 32u) {
            const uint32_t cn = nb - k0 < 32u ? nb - k0 : 32u;
            if constexpr (Cap > 6u) {
                wr0 = s_row[hw];
                sr0 = s_row[8u + hw];
            }
            const bool lane_on = (ai < active) && sub < cn;
            uint4 w0 = make_uint4(0, 0, 0, 0);
            uint32_t s0 = 0u;
            if (lane_on) {
                const uint32_t g = k0 + sub;
                w0 = ld128_b64<3u>(sw, wr0 + (g << 4u));
                s0 = h::ld16_stream(ssc, sr0 + (g << 1u));
            }
            if constexpr (Cap == 4u) {
                sl_fill_group<0, 4, Cap, GS>(a, s_off, sact, k0, cn, q, meta);
                __syncthreads();
                if (sub < cn) sl_dot_group<0, 4, Cap, GS>(acc, q, meta, sub, w0, h::h2f(s0));
                __syncthreads();
            } else if constexpr (Cap == 6u) {
                sl_fill_group<0, 4, Cap, GS>(a, s_off, sact, k0, cn, q, meta);
                __syncthreads();
                if (sub < cn) sl_dot_group<0, 4, Cap, GS>(acc, q, meta, sub, w0, h::h2f(s0));
                __syncthreads();
                sl_fill_group<4, 2, Cap, GS>(a, s_off, sact, k0, cn, q, meta);
                __syncthreads();
                if (sub < cn) sl_dot_group<4, 2, Cap, GS>(acc, q, meta, sub, w0, h::h2f(s0));
                __syncthreads();
            } else {
                sl_fill_group<0, 4, Cap, GS>(a, s_off, sact, k0, cn, q, meta);
                __syncthreads();
                if (sub < cn) sl_dot_group<0, 4, Cap, GS>(acc, q, meta, sub, w0, h::h2f(s0));
                __syncthreads();
                sl_fill_group<4, 4, Cap, GS>(a, s_off, sact, k0, cn, q, meta);
                __syncthreads();
                if (sub < cn) sl_dot_group<4, 4, Cap, GS>(acc, q, meta, sub, w0, h::h2f(s0));
                __syncthreads();
                sl_fill_group<8, 4, Cap, GS>(a, s_off, sact, k0, cn, q, meta);
                __syncthreads();
                if (sub < cn) sl_dot_group<8, 4, Cap, GS>(acc, q, meta, sub, w0, h::h2f(s0));
                __syncthreads();
            }
        }
        if constexpr (Cap > 6u) gid = s_row[16u + hw];
        const bool valid = ai < active;
        #pragma unroll
        for (uint32_t m = 0; m < Cap; ++m) {
            const float score = h::warp32_sum(acc[m]);
            if (!sub && valid) {
                sl::Pair cur = winners[m][hw];
                h::head_merge(cur.value, cur.index, score, gid);
                winners[m][hw] = cur;
            }
        }
        if constexpr (Cap > 6u) __syncthreads();
    }
    __syncthreads();
    if (tid < M) {
        sl::Pair pair{-INFINITY, seed_id};
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k)
            h::head_merge(pair.value, pair.index, winners[tid][k].value, winners[tid][k].index);
        auto part = reinterpret_cast<Global<U2>>(d.part);
        part[h::umul24(tid, nwg) + wg] = {h::as_u32(pair.value), pair.index};
    }
    h::head_grid_barrier(d.bar, nwg, d.epoch, d.status);
    if (wg || h::abort_requested(d.status)) return;

    {
        const unsigned post = tid;
        for (unsigned m = post >> 5; m < M; m += 8u) {
            const unsigned sub2 = post & 31u;
            sl::Pair pair{-INFINITY, seed_id};
            const auto part = reinterpret_cast<Global<const U2>>(d.part) + h::umul24(m, nwg);
            for (uint32_t i = sub2; i < nwg; i += 32u) {
                const U2 p = __builtin_nontemporal_load(part + i);
                h::head_merge(pair.value, pair.index, h::as_f32(p[0]), p[1]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(pair.value, off, 32);
                const uint32_t oi = __shfl_xor(pair.index, off, 32);
                h::head_merge(pair.value, pair.index, ov, oi);
            }
            if (!sub2) winners[m][0] = pair;
        }
    }
    __syncthreads();
    sl::Pair pair{};
    if (tid < M) pair = winners[tid][0];
    if (d.tp_n > 1u && !exchange_sl<Cap>(a, pair)) return;
    if (tid < M) {
        const uint64_t dst = d.out_next + h::umul24(tid, a.out_stride);
        bar::store_nt4(dst, pair.index);
        bar::store_nt4(dst + sl::kNextLogitOffset, h::as_u32(pair.value));
    }
}
}  // namespace

#if defined(VJ_DS41_HEAD_SL_M1)
extern "C" __global__ __launch_bounds__(vjds41headsl::kThreads, 6) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_head_sl_m1(const vjds41headsl::SingleArgs a) {
    head_sl_single_body(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#elif defined(VJ_DS41_HEAD_SL_M4)
extern "C" __global__ __launch_bounds__(vjds41headsl::kThreads)
void vj_ds41_head_sl_m4(const vjds41headsl::BatchArgs a) {
    head_sl_batch_body<4>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#elif defined(VJ_DS41_HEAD_SL_M6)
extern "C" __global__ __launch_bounds__(vjds41headsl::kThreads)
void vj_ds41_head_sl_m6(const vjds41headsl::BatchArgs a) {
    head_sl_batch_body<6>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#elif defined(VJ_DS41_HEAD_SL_M12)
extern "C" __global__ __launch_bounds__(vjds41headsl::kThreads)
void vj_ds41_head_sl_m12(const vjds41headsl::BatchArgs a) {
    head_sl_batch_body<12>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}
#endif

#endif  // HIP && !CPU_EMU
