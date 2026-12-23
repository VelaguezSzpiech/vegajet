// SPDX-License-Identifier: AGPL-3.0-only
// Tiled causal Flash-MLA prefill for the DS-style sparse attention (gfx906, MI50).
//
// One workgroup = kPreQueries = 8 consecutive queries of ONE head (one wave64 per query, 512 threads);
// lane l owns dims [8l, 8l+8) of every query. The KV stream is split in two phases:
//
//   W  sliding-window rows, shared by the tile: the per-tile span list holds the union of the 8 queries'
//      windows (<= 136 rows, oldest first). Each span row is decoded ONCE into LDS as fp32 and then
//      scored + accumulated by all 8 query waves that may see it (each query masks by its own
//      [win_lo, win_hi) slice of the span). That is up to ~8x fewer window-row bytes than one WG per
//      query, the same byte mechanism as the absorbed-latent flash prefill.
//   C  compressed selected rows: each query walks its own sorted list (<=512 ids, -1 = skip). A row is
//      still K and V at once, so it is decoded once per query and feeds both the dot and the P.V.
//
// Online softmax is the exact sparse_attn form: scores_max starts at -1e30 (an all-masked query yields
// zero output, not NaN), invalid rows score -inf, and the attention sink joins the denominator only.
// Epilogue per query: inverse RoPE on dims [448, 512), then E4M3 codes + E8M0 scales (block 32, floor
// 1e-4, power-of-two scale 2^ceil(log2(amax/448))).
#include "vj_mla_attn_abi.hpp"
#include "vj_mla_attn_common.hpp"

using namespace vjmla;
namespace abi = vjmla_abi;

namespace {

__device__ __forceinline__ float decode_win_dim(const Buf& kv, uint32_t row_off, uint32_t dim) {
    const uint32_t c = kv.u8(row_off + dim);
    const uint32_t eb = kv.u8(row_off + 512u + (dim >> 5));
    return __half2float(__ushort_as_half(static_cast<uint16_t>(e4m3_f16bits(c)))) * (e8m0_val(eb) * 256.0f);
}

// One valid row through the online softmax and the P.V accumulation.
__device__ __forceinline__ void row_accumulate(const float qn[8], float qmax, float sm_scale, const float kv[8],
                                               float& mx, float& den, float acc[8]) {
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

}  // namespace

extern "C" __global__ __launch_bounds__(512, 2) void vj_mla_flash_prefill(abi::FlashArgs a) {
    __shared__ float s_win[abi::kPreWinChunk][kD];  // 8,192 B: declared in-kernel so it lands in LDS
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7 -> query slot of this tile
    const uint32_t lane = tid & 63u;
    const uint64_t desc_va = a.desc;
    const uint32_t heads = c_u32(desc_va, 88u), n_tiles = c_u32(desc_va, 92u);
    const uint32_t span = c_u32(desc_va, 96u), n_cmp = c_u32(desc_va, 100u);
    const uint32_t q_st = c_u32(desc_va, 104u), oq_st = c_u32(desc_va, 108u), os_st = c_u32(desc_va, 112u);
    const uint32_t dim = c_u32(desc_va, 116u), rotd = c_u32(desc_va, 120u);
    const float sm_scale = c_f32(desc_va, 124u);
    const uint32_t M = a.M;
    const uint32_t want_tiles = (M + abi::kPreQueries - 1u) / abi::kPreQueries;
    if (M == 0u || M > 4096u || heads == 0u || heads > abi::kMaxHeads || dim != kD || rotd != kRope ||
        span == 0u || span > abi::kPreMaxSpan || n_cmp > kMaxCmp || n_tiles != want_tiles ||
        q_st < heads * kD * 4u || oq_st < heads * kD || os_st < heads * 16u || gridDim.x != n_tiles ||
        gridDim.y != heads) {
        mla_refuse(reinterpret_cast<uint32_t*>(a.status), 1u);
        return;
    }
    const uint32_t h = blockIdx.y;
    const uint32_t m0 = blockIdx.x * abi::kPreQueries;
    const uint32_t m = m0 + wave;
    const bool live = m < M;

    const Buf rq(c_u64(desc_va, 0u));
    const Buf rwk(c_u64(desc_va, 8u));
    const Buf rck(c_u64(desc_va, 16u));
    const Buf rspan(c_u64(desc_va, 24u));
    const Buf rlo(c_u64(desc_va, 32u));
    const Buf rhi(c_u64(desc_va, 40u));
    const Buf rci(c_u64(desc_va, 48u));
    const Buf rsink(c_u64(desc_va, 56u));
    const Buf rrope(c_u64(desc_va, 64u));
    const Buf roq(c_u64(desc_va, 72u));
    const Buf ros(c_u64(desc_va, 80u));
    const uint64_t sink_va = c_u64(desc_va, 56u);
    const bool has_sink = sink_va != 0ull;

    // ---- this wave's query, normalised to the head abs-max (16 B aligned v4 loads) ------------------
    float qn[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qmax = 0.0f;
    if (live) {
        const uint32_t qo = m * q_st + h * kD * 4u + lane * 32u;
        const uint4 qa = rq.v4(qo);
        const uint4 qb = rq.v4(qo + 16u);
        qn[0] = __uint_as_float(qa.x); qn[1] = __uint_as_float(qa.y);
        qn[2] = __uint_as_float(qa.z); qn[3] = __uint_as_float(qa.w);
        qn[4] = __uint_as_float(qb.x); qn[5] = __uint_as_float(qb.y);
        qn[6] = __uint_as_float(qb.z); qn[7] = __uint_as_float(qb.w);
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) amax = fmaxf(amax, fabsf(qn[i]));
        qmax = wave_max64(amax);
        const float inv = qmax > 0.0f ? (1.0f / qmax) : 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) qn[i] *= inv;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mx = -INFINITY, den = 0.0f;

    // ---- phase W: shared window span streamed through LDS (kPreWinChunk rows per chunk) -------------
    const uint32_t span_off = blockIdx.x * span * 4u;
    const uint32_t lo = live ? rlo.u32(m * 4u) : 0u;
    const uint32_t hi = live ? rhi.u32(m * 4u) : 0u;
    for (uint32_t r0 = 0u; r0 < span; r0 += abi::kPreWinChunk) {
        const uint32_t cnt = (span - r0) < abi::kPreWinChunk ? (span - r0) : abi::kPreWinChunk;
        // All 512 threads decode one dim each of every row in this chunk.
        for (uint32_t i = 0u; i < cnt; ++i) {
            const int32_t id = static_cast<int32_t>(rspan.u32(span_off + (r0 + i) * 4u));
            float v = 0.0f;
            if (id >= 0) v = decode_win_dim(rwk, static_cast<uint32_t>(id) * abi::kWinRowBytes, tid);
            s_win[i][tid] = v;
        }
        __syncthreads();
        if (live) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t r = r0 + i;
                if (r < lo || r >= hi) continue;
                const int32_t id = static_cast<int32_t>(rspan.u32(span_off + r * 4u));
                if (id < 0) continue;
                float kv[8];
#pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) kv[j] = s_win[i][lane * 8u + j];
                row_accumulate(qn, qmax, sm_scale, kv, mx, den, acc);
            }
        }
        __syncthreads();
    }

    // ---- phase C: per-query compressed selected rows (sorted list, -1 = skip) -----------------------
    if (live) {
        const uint32_t list_off = m * n_cmp * 4u;
        for (uint32_t j = 0u; j < n_cmp; ++j) {
            const int32_t id = static_cast<int32_t>(rci.u32(list_off + j * 4u));
            if (id < 0) continue;
            float kv[8];
            load_cmp8(rck, static_cast<uint32_t>(id) * abi::kCmpRowBytes, lane, kv);
            row_accumulate(qn, qmax, sm_scale, kv, mx, den, acc);
        }
    }

    // ---- epilogue: sink into the denominator, inverse RoPE, E4M3/E8M0 quantise ----------------------
    if (live) {
        const float sink_v = has_sink ? rsink.f32(h * 4u) : 0.0f;
        const float M2 = has_sink ? fmaxf(mx, sink_v) : mx;
        float out[8];
        if (M2 == -INFINITY) {
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) out[i] = 0.0f;
        } else {
            const float sc = (mx == -INFINITY) ? 0.0f : __expf(mx - M2);
            const float den_tot = fmaf(den, sc, has_sink ? __expf(sink_v - M2) : 0.0f);
            const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) out[i] = acc[i] * sc * inv;
        }
        inv_rope8(out, lane, rrope, m * 64u * 4u);
        quant_store8(out, lane, roq, m * oq_st + h * kD, ros, m * os_st + h * 16u);
    }
}
