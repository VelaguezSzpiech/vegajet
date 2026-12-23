// SPDX-License-Identifier: AGPL-3.0-only
// Deterministic 7-WG Split-KV sparse MLA for gfx906 (DS-style direct-score geometry).
//
// One query, H heads, up to 640 attended rows (<=128 window + <=512 compressed selected rows). Each
// head is split across wph workgroups (7 at H=64: 448 WGs of one wave64); split sp owns the balanced
// contiguous slice [floor(nt*sp/wph), floor(nt*(sp+1)/wph)) of the gather list and writes its
// unnormalised partial (acc[512] | mx | den) to its workspace slot. Determinism contract (gfx906 ISA):
//   producer: global_store_dword ... glc slc for every partial, explicit s_waitcnt vmcnt(0)/lgkmcnt(0)
//             drain, __syncthreads(), __threadfence() on the releasing thread, then a per-head barrier
//             (counter on one 64 B line, toggling sense on another);
//   consumer: after the barrier release, __threadfence_system() (lowers to buffer_wbinvl1_vol) on the
//             merging workgroup, then glc slc loads in fixed split order 0..wph-1.
// Every workgroup of a head runs the same fixed merge order, so the output is bit-identical run to run.
//
// The K and V operand is the same 512-wide row, so a row is decoded once and feeds both the score and
// the P.V accumulation. Lane l owns dims [8l, 8l+8) (= 8 floats, one 32/16-element block scale).
// Epilogue: inverse RoPE on the last 64 dims, then E4M3 codes + E8M0 scales (block 32, floor 1e-4,
// power-of-two scale 2^ceil(log2(amax/448))).
#include "vj_mla_attn_abi.hpp"
#include "vj_mla_attn_common.hpp"

using namespace vjmla;
namespace abi = vjmla_abi;

namespace {

constexpr uint64_t kSpinTimeoutTicks = 200000000ull;  // s_memrealtime 100 MHz: 2 s

// Per-head reusable barrier: lane 0 arrives, the last of `wph` workgroups resets the counter, fences
// and toggles the sense line; the others spin on the sense line with a bounded timeout.
__device__ __forceinline__ bool mla_split_arrive(uint64_t hbar, uint32_t wph, uint32_t* status) {
    const uint32_t lane = threadIdx.x & 63u;
    bool ok = true;
    if (lane == 0u) {
        __threadfence();
        const uint32_t old_sense = ld_glc_slc(hbar + 64ull);
        using LGPU32 = uint32_t __attribute__((address_space(1)))*;
        LGPU32 cnt = reinterpret_cast<LGPU32>(hbar);
        const uint32_t arrived = __atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED) + 1u;
        if (arrived == wph) {
            st_glc_slc(hbar, 0u);
            drain_all();
            __threadfence();
            st_glc_slc(hbar + 64ull, old_sense ^ 1u);
        } else {
            const uint64_t t0 = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
            for (uint32_t spin = 0u;; ++spin) {
                if (ld_glc_slc(hbar + 64ull) != old_sense) break;
                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0) >= kSpinTimeoutTicks) {
                    if (status) st_glc_slc(reinterpret_cast<uint64_t>(status), 2u);
                    ok = false;
                    break;
                }
                if (spin >= 32u) __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    return ok;
}

// Merge the wph partials of head h in fixed split order; every lane owns 8 dims.
__device__ __forceinline__ void mla_split_merge(uint64_t head_base, uint32_t wph, uint32_t lane, bool has_sink,
                                                float sink_v, float out[8]) {
    float M = has_sink ? sink_v : -INFINITY;
#pragma unroll 1
    for (uint32_t sp = 0u; sp < wph; ++sp) {
        const uint64_t s = head_base + static_cast<uint64_t>(sp) * abi::kSlotBytes;
        M = fmaxf(M, __uint_as_float(ld_glc_slc(s + 512ull * 4ull)));
    }
    float den_tot = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) out[i] = 0.0f;
    if (M > -INFINITY) {
        if (has_sink) den_tot = __expf(sink_v - M);
#pragma unroll 1
        for (uint32_t sp = 0u; sp < wph; ++sp) {
            const uint64_t s = head_base + static_cast<uint64_t>(sp) * abi::kSlotBytes;
            const float ms = __uint_as_float(ld_glc_slc(s + 512ull * 4ull));
            if (ms == -INFINITY) continue;
            const float w = __expf(ms - M);
            den_tot = fmaf(__uint_as_float(ld_glc_slc(s + 513ull * 4ull)), w, den_tot);
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i)
                out[i] = fmaf(__uint_as_float(ld_glc_slc(s + static_cast<uint64_t>(lane * 8u + i) * 4ull)), w, out[i]);
        }
        const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) out[i] *= inv;
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(64, 4) void vj_mla_splitkv(abi::SplitArgs a) {
    const uint32_t lane = threadIdx.x & 63u;
    const uint64_t desc_va = a.desc;
    // Descriptor fields: uniform scalar reads from the constant address space (s_load_dword).
    const uint32_t heads = c_u32(desc_va, 80u), dim = c_u32(desc_va, 84u), rotd = c_u32(desc_va, 88u);
    const uint32_t n_win = c_u32(desc_va, 92u), n_cmp = c_u32(desc_va, 96u);
    const uint32_t win_st = c_u32(desc_va, 100u), cmp_st = c_u32(desc_va, 104u);
    const float sm_scale = c_f32(desc_va, 108u);
    const uint32_t wph = a.wph;
    if (heads == 0u || heads > abi::kMaxHeads || dim != kD || rotd != abi::kRopeDim || n_win > kMaxWin || n_cmp > kMaxCmp ||
        (n_win + n_cmp) > kMaxRows || win_st < abi::kWinRowBytes || cmp_st < abi::kCmpRowBytes || wph == 0u || wph > abi::kSplitWph ||
        gridDim.x != heads * wph) {
        mla_refuse(reinterpret_cast<uint32_t*>(a.status), 1u);
        return;
    }
    const uint64_t ws_va = c_u64(desc_va, 72u);
    if (wph > 1u && ws_va == 0ull) {
        mla_refuse(reinterpret_cast<uint32_t*>(a.status), 1u);
        return;
    }
    const uint32_t h = blockIdx.x / wph;
    const uint32_t sp = blockIdx.x % wph;
    const uint32_t nt = n_win + n_cmp;
    const uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(nt) * sp) / wph);
    const uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(nt) * (sp + 1u)) / wph);

    const Buf rq(c_u64(desc_va, 0u));
    const Buf rwk(c_u64(desc_va, 8u));
    const Buf rck(c_u64(desc_va, 16u));
    const Buf rwi(c_u64(desc_va, 24u));
    const Buf rci(c_u64(desc_va, 32u));
    const Buf rsink(c_u64(desc_va, 40u));
    const Buf rrope(c_u64(desc_va, 48u));
    const Buf roq(c_u64(desc_va, 56u));
    const Buf ros(c_u64(desc_va, 64u));
    const uint64_t sink_va = c_u64(desc_va, 40u);
    const bool has_sink = sink_va != 0ull;

    // ---- q of head h, normalised to the head abs-max (fp32 factor kept out of the score) ----------
    const uint32_t q_off = h * kD * 4u;
    const uint4 qa = rq.v4(q_off + lane * 32u);
    const uint4 qb = rq.v4(q_off + lane * 32u + 16u);
    float qn[8];
    qn[0] = __uint_as_float(qa.x); qn[1] = __uint_as_float(qa.y);
    qn[2] = __uint_as_float(qa.z); qn[3] = __uint_as_float(qa.w);
    qn[4] = __uint_as_float(qb.x); qn[5] = __uint_as_float(qb.y);
    qn[6] = __uint_as_float(qb.z); qn[7] = __uint_as_float(qb.w);
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) amax = fmaxf(amax, fabsf(qn[i]));
    const float qmax = wave_max64(amax);
    const float inv_qmax = qmax > 0.0f ? (1.0f / qmax) : 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) qn[i] *= inv_qmax;

    // ---- Split score: online softmax over this split's slice, sinks excluded ------------------------
    float acc[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) acc[i] = 0.0f;
    float mx = -INFINITY, den = 0.0f;
    for (uint32_t r = lo; r < hi; ++r) {
        float kv[8];
        if (r < n_win) {
            const int32_t id = static_cast<int32_t>(rwi.u32(r * 4u));
            if (id < 0) continue;
            load_win8(rwk, static_cast<uint32_t>(id) * win_st, lane, kv);
        } else {
            const int32_t id = static_cast<int32_t>(rci.u32((r - n_win) * 4u));
            if (id < 0) continue;
            load_cmp8(rck, static_cast<uint32_t>(id) * cmp_st, lane, kv);
        }
        float dot = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) dot = fmaf(qn[i], kv[i], dot);
        const float score = wave_sum64(dot) * qmax * sm_scale;
        const float next = fmaxf(mx, score);
        const float keep = (mx > -INFINITY) ? __expf(mx - next) : 0.0f;
        const float w = __expf(score - next);
        den = fmaf(den, keep, w);
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) acc[i] = fmaf(w, kv[i], acc[i] * keep);
        mx = next;
    }

    float out[8];
    if (wph > 1u) {
        // ---- MlaSplitScore: publish partials with glc slc, drain, fence, per-head barrier ----------
        const uint32_t slot_idx = h * wph + sp;
        const uint64_t slot = ws_va + static_cast<uint64_t>(slot_idx) * abi::kSlotBytes;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i)
            st_glc_slc(slot + static_cast<uint64_t>(lane * 8u + i) * 4ull, __float_as_uint(acc[i]));
        if (lane == 0u) {
            st_glc_slc(slot + 512ull * 4ull, __float_as_uint(mx));
            st_glc_slc(slot + 513ull * 4ull, __float_as_uint(den));
        }
        drain_all();
        __syncthreads();
        const uint64_t hbar = ws_va + abi::kSplitDataBytes + static_cast<uint64_t>(h) * abi::kBarLineBytes;
        (void)mla_split_arrive(hbar, wph, reinterpret_cast<uint32_t*>(a.status));
        if (sp != 0u) return;
        // ---- MlaSplitMerge (merging workgroup): acquire fence, fixed split order 0..wph-1 ----------
        __threadfence_system();  // buffer_wbinvl1_vol: the CU's L1 no longer holds stale partial lines
        const uint64_t head_base = ws_va + static_cast<uint64_t>(h) * static_cast<uint64_t>(wph) * abi::kSlotBytes;
        const float sink_v = has_sink ? rsink.f32(h * 4u) : 0.0f;
        mla_split_merge(head_base, wph, lane, has_sink, sink_v, out);
    } else {
        // Single-workgroup direct path (wph == 1): finalise from local state.
        const float sink_v = has_sink ? rsink.f32(h * 4u) : 0.0f;
        const float M = has_sink ? fmaxf(mx, sink_v) : mx;
        if (M == -INFINITY) {
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) out[i] = 0.0f;
        } else {
            const float sc_local = (mx == -INFINITY) ? 0.0f : __expf(mx - M);
            const float den_tot = fmaf(den, sc_local, has_sink ? __expf(sink_v - M) : 0.0f);
            const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) out[i] = acc[i] * sc_local * inv;
        }
    }

    inv_rope8(out, lane, rrope, 0u);
    quant_store8(out, lane, roq, h * kD, ros, h * 16u);
}
