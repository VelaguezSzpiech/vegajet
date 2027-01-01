// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_attn.hpp"
using namespace vegajet::q4;
#ifdef VJ_Q4_LONG_QSA
#include "ops/kernels/q4/q4_long_select.hiph"
#endif

// Runs on submission, never on speculative recording. A zero position is a dense
// row to both scan and select: neither kernel touches its private top list.
extern "C" __global__ __launch_bounds__(64) void vj_q4_index_plan(IndexPlanKA a) {
    const uint32_t m = threadIdx.x;
    if (m >= kMaxBatch) return;
    auto& p = *VJ_GLOBAL_PTR(IndexState, a.state);
    // Rotate even absent slots, so reordering or growth cannot skew phases.
    const bool due = p.skip[m] != 0;
    p.skip[m] = a.decode ? !due : 0u;
    if (!a.decode || m >= a.rows) {
        p.next[m] = 0;
        if (a.decode) p.scan[m] = 0;
        return;
    }
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.ids)[m];
    const bool sparse = ((pos + 1u) >> 2) > (a.budget >> 2);
    const bool warm = sparse && p.next[m] == pos && p.sid[m] == sid;
    const bool skip = warm && a.stride && due == bool(m & 1u);
    p.next[m] = sparse ? pos + 1u : 0u;
    p.sid[m] = sid;
    p.scan[m] = skip ? 0u : pos;
    p.borrow[m] = warm ? 0u : pos;
    // For exactly one step the tail can include four tokens. Keep the old
    // block frontier, not the old token position. No extra top slot needed.
    p.visible[m] = pos | (skip && (pos & 3u) == 3u ? 0x80000000u : 0u);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_index_copy(IndexCopyKA a) {
    const uint32_t m = blockIdx.x;
    if (VJ_GLOBAL_PTR(const uint32_t, a.mask)[m]) return;
    for (uint32_t t = threadIdx.x; t < a.count; t += 256u) {
        const uint32_t at = m * a.count + t;
        VJ_GLOBAL_PTR(uint32_t, a.dst)[at] = VJ_GLOBAL_PTR(const uint32_t, a.src)[at];
    }
}

// Packed arithmetic from vj_q4_full_attn, specialized for the extended tail.
// Keep the original module (and the hot path with stride off) unchanged.
static_assert(kDenseScoreStride >= kIdxBudget + 4);
struct reuse_AttnRow {
    uint32_t n, n_blocks, max_blocks;
    bool sparse;
    const uint32_t* top;
    __device__ __forceinline__ uint32_t token(uint32_t i) const {
        if (!sparse) return i;
        if (i < (max_blocks << 2)) return (top[i >> 2] << 2) + (i & 3u);
        return (n_blocks << 2) + (i - (max_blocks << 2));
    }
};
__device__ __forceinline__ reuse_AttnRow reuse_attn_row(const FullAttnKA& a, uint32_t m) {
    const uint32_t encoded = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    const uint32_t pos = encoded & 0x7fffffffu;
    reuse_AttnRow r;
    r.n_blocks = ((pos + 1u) >> 2) - (encoded >> 31);
    r.max_blocks = a.idx_budget >> 2;
    r.sparse = r.n_blocks > r.max_blocks;
    r.top = VJ_GLOBAL_PTR(const uint32_t, a.top_blocks) + uint64_t(m) * r.max_blocks;
    r.n = r.sparse ? (r.max_blocks << 2) + (pos + 1u) - (r.n_blocks << 2) : pos + 1u;
    return r;
}
struct reuse_HeadSet { uint32_t first, count; };
// Set s of up to H local query heads of one K/V head.
template<uint32_t H>
__device__ __forceinline__ reuse_HeadSet reuse_head_set(const FullAttnKA& a, uint32_t s) {
    const uint32_t room = 8u - (a.q_head0 & 7u), low = a.q_heads < room ? a.q_heads : room, sets = (low + H - 1u) / H;
    const uint32_t first = s < sets ? s * H : low + (s - sets) * H, end = s < sets ? low : a.q_heads;
    return {first, first >= end ? 0u : end - first < H ? end - first : H};
}

// Grid (q_heads, M). scores[i] becomes exp(scores[i] - max), 0 behind the end; the sum goes to ka.partial[row].
extern "C" __global__ __launch_bounds__(256) void vj_q4_reuse_attn_weights(const AttnSplitKA ka) {
    __shared__ float s_w[4];
    const uint32_t tid = threadIdx.x, m = blockIdx.y, row = m * ka.attn.q_heads + blockIdx.x;
    const uint32_t n = reuse_attn_row(ka.attn, m).n;
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    float mx = -3.40282347e+38f;
#pragma unroll 4
    for (uint32_t i = tid; i < n; i += 256u) mx = fmaxf(mx, scores[i]);
    mx = vjred::max32_dpp(mx);
    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
    if ((tid & 63u) == 0u) s_w[tid >> 6] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    __syncthreads();
    float sum = 0.f;
#pragma unroll 4
    for (uint32_t i = tid; i < n; i += 256u) {
        const float e = expf(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    if (tid >= (n & 255u) && tid < ((n + 3u) & ~3u) - (n & ~255u)) scores[(n & ~255u) + tid] = 0.f;  // up to 3 unused places of the last four
    sum = vjred::sum64_dpp(sum);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = sum;
    __syncthreads();
    if (tid == 0u) VJ_GLOBAL_PTR(float, ka.partial)[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

// As shared_scores_impl: one wave takes 4 neighbouring keys, here 4 neighbouring channels per lane.
template<uint32_t H>
__device__ __forceinline__ void reuse_packed_scores_impl(const AttnSplitKA& ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u;
    const reuse_HeadSet hs = reuse_head_set<H>(a, blockIdx.x);
    const reuse_AttnRow R = reuse_attn_row(a, m);
    const uint32_t n = R.n, first = (blockIdx.z * 4u + Q4_UNIFORM(threadIdx.x >> 6)) * 4u;
    if (first >= n || !hs.count) return;
    const uint32_t stride = a.kv_n * (kPackKey / 4u);
    const uint32_t row = m * a.q_heads + hs.first, sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const float* q = VJ_GLOBAL_PTR(const float, a.q_gate) + row * 512u + lane * 4u;
    const uint32_t* keys = VJ_GLOBAL_PTR(const uint32_t, a.k_cache) + uint64_t(sid) * a.max_seq * stride + (((a.q_head0 + hs.first) >> 3) - a.kv0) * (kPackKey / 4u);
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    float query[H][4];
#pragma unroll
    for (uint32_t h = 0; h < H; ++h)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) query[h][j] = h < hs.count ? q[h * 512u + j] : 0.f;
#pragma unroll 1
    for (uint32_t i = first; i < n; i += a.pad0 * 16u) {
        const uint32_t block = R.token(i), mine = i + (lane & 3u) < n ? lane & 3u : 0u;
        uint32_t k[4];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) k[u] = keys[(block + (i + u < n ? u : 0u)) * stride + lane];
        const uint32_t scale = keys[(block + mine) * stride + 64u];
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t h = 0; h < H; ++h) {
            if (h >= hs.count) break;
            float dot[4];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                float d = query[h][0] * float(int8_t(k[u]));
                d = fmaf(query[h][1], float(int8_t(k[u] >> 8)), d);
                d = fmaf(query[h][2], float(int8_t(k[u] >> 16)), d);
                dot[u] = fmaf(query[h][3], float(int32_t(k[u]) >> 24), d);
            }
            vjred::sum<4>(dot, 64u, lane);
            if (lane < 4u && i + lane < n) scores[h * kDenseScoreStride + i + lane] = dot[0] * (f16_bits_to_f32(uint16_t(scale)) * .0625f);
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_reuse_scores_packed(const AttnSplitKA ka) { reuse_packed_scores_impl<3>(ka); }

// Grid (4 * sets, M). G waves own the same 64 channels and P = kAttnParts / G partial sums each; the running total passes
// from wave to wave in local memory, in the order of the parts.
template<uint32_t H, uint32_t G, bool Packed = false>
__device__ __forceinline__ void reuse_shared_values_impl(const AttnSplitKA& ka) {
    constexpr uint32_t P = kAttnParts / G, stride = 4u * kAttnParts;
    __shared__ float s_total[H][64];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u, w = Q4_UNIFORM(threadIdx.x >> 6), c = (blockIdx.x & 3u) * 64u + lane;
    const reuse_HeadSet hs = reuse_head_set<H>(a, blockIdx.x >> 2);
    if (!hs.count) return;
    const reuse_AttnRow R = reuse_attn_row(a, m);
    const uint32_t n = R.n, row = m * a.q_heads + hs.first, sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint16_t* values = VJ_GLOBAL_PTR(const uint16_t, a.v_cache) + uint64_t(sid) * a.max_seq * 512u + ((a.q_head0 + hs.first) >> 3) * 256u + c;
    const uint8_t* packed = VJ_GLOBAL_PTR(const uint8_t, a.v_cache) + (uint64_t(sid) * a.max_seq * a.kv_n + ((a.q_head0 + hs.first) >> 3) - a.kv0) * kPackValue;
    // Value of channel c at a position, from either cache.
    const auto load = [&](uint32_t t) -> uint32_t {
        if constexpr (!Packed) return values[t * 512u];
        const uint8_t* p = packed + t * a.kv_n * kPackValue;
        return uint32_t(p[c >> 1]) << 16 | reinterpret_cast<const uint16_t*>(p + 128u)[c >> 5];
    };
    const auto value = [&](uint32_t v) -> float {
        if constexpr (!Packed) return f16_bits_to_f32(uint16_t(v));
        return float(int32_t(v << (c & 1u ? 8u : 12u)) >> 28) * f16_bits_to_f32(uint16_t(v));
    };
    const float* weights = VJ_GLOBAL_PTR(const float, ka.scores) + row * kDenseScoreStride;
    float part[P][H];
#pragma unroll
    for (uint32_t p = 0; p < P; ++p) {
#pragma unroll
        for (uint32_t h = 0; h < H; ++h) part[p][h] = 0.f;
#pragma unroll 1
        for (uint32_t i = (w * P + p) * 4u; i < n; i += 2u * stride) {
            const bool two = i + stride < n;
            const uint32_t t0 = R.token(i), t1 = two ? R.token(i + stride) : t0;
            const uint32_t left0 = n - i, left1 = two ? n - i - stride : 0u;
            uint32_t v[8];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                v[u] = load(t0 + (u < left0 ? u : 0u));
                v[4u + u] = load(t1 + (u < left1 ? u : 0u));
            }
#pragma unroll
            for (uint32_t h = 0; h < H; ++h) {
                if (h >= hs.count) break;
                const float* e = weights + h * kDenseScoreStride + i;
                const float e0 = e[0], e1 = e[1], e2 = e[2], e3 = e[3];
                float x = part[p][h];
                x = fmaf(e0, value(v[0]), x);
                x = fmaf(e1, value(v[1]), x);
                x = fmaf(e2, value(v[2]), x);
                x = fmaf(e3, value(v[3]), x);
                if (two) {
                    const float f0 = e[stride], f1 = e[stride + 1u], f2 = e[stride + 2u], f3 = e[stride + 3u];
                    x = fmaf(f0, value(v[4]), x);
                    x = fmaf(f1, value(v[5]), x);
                    x = fmaf(f2, value(v[6]), x);
                    x = fmaf(f3, value(v[7]), x);
                }
                part[p][h] = x;
            }
        }
    }
#pragma unroll 1
    for (uint32_t g = 0; g < G; ++g) {
        if (w == g) {
#pragma unroll
            for (uint32_t h = 0; h < H; ++h) {
                float x = g ? s_total[h][lane] : 0.f;
#pragma unroll
                for (uint32_t p = 0; p < P; ++p) x += part[p][h];
                s_total[h][lane] = x;
            }
        }
        __syncthreads();
    }
    if (w >= H || w >= hs.count) return;  // G >= H: every head gets its own wave for the last part
    const uint32_t r = row + w, out = r * 256u + c;
    const float gate = VJ_GLOBAL_PTR(const float, a.q_gate)[r * 512u + 256u + c];
    quant32_halfwave((s_total[w][lane] / VJ_GLOBAL_PTR(const float, ka.partial)[r]) * sigmoid_dev(gate), VJ_GLOBAL_PTR(int8_t, a.out_xq) + out,
                     (lane & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd) + (out >> 5),
                     (lane & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs) + (out >> 5));
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_reuse_values_packed(const AttnSplitKA ka) { reuse_shared_values_impl<8, 16, true>(ka); }

// Aligned one-KV shard, grid (2, rows, pad0). Four query heads and four
// neighboring keys per wave. Query h sits in slot h XOR (lane & 3): the
// first two XOR stages can reduce without selecting the operands per lane.
extern "C" __global__ __launch_bounds__(256) void vj_q4_scores_four(const AttnSplitKA ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u;
    const auto R = reuse_attn_row(a, m);
    const uint32_t start = (blockIdx.z * 4u + Q4_UNIFORM(threadIdx.x >> 6)) * 4u;
    if (start >= R.n) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t valid = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] & 0x7fffffffu) + 1u;
    const uint32_t row = m * 8u + blockIdx.x * 4u;
    const float* query = VJ_GLOBAL_PTR(const float, a.q_gate) + row * 512u + lane * 4u;
    float* dest = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    const uint8_t* src = VJ_GLOBAL_PTR(const uint8_t, a.k_cache) + uint64_t(sid) * a.max_seq * kPackKey;
    const Srd keys = make_srd(src, valid * kPackKey);
    float q[4][4];
#pragma unroll
    for (uint32_t h = 0; h < 4; ++h)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) q[h][j] = query[(h ^ (lane & 3u)) * 512u + j];
#pragma unroll 1
    for (uint32_t i = start; i < R.n; i += a.pad0 * 16u) {
        const uint32_t t = R.token(i), base = t * kPackKey, token = (lane >> 2) & 3u;
        uint32_t k[4];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
#ifdef Q4_EMU
            if (t + u >= valid) { k[u] = 0; continue; } // emulate bounded SRD at a short tail
#endif
            k[u] = buf_ld<uint32_t>(keys, base + lane * 4u + u * kPackKey);
        }
        uint32_t scale = 0;
#ifdef Q4_EMU
        if (t + token < valid)
#endif
        scale = buf_ld<uint32_t>(keys, base + token * kPackKey + 256u);
        Q4_SCHED_BARRIER();
        float dot[4];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            float d[4];
#pragma unroll
            for (uint32_t h = 0; h < 4; ++h) {
                float x = q[h][0] * float(int8_t(k[u]));
                x = fmaf(q[h][1], float(int8_t(k[u] >> 8)), x);
                x = fmaf(q[h][2], float(int8_t(k[u] >> 16)), x);
                d[h] = fmaf(q[h][3], float(int32_t(k[u]) >> 24), x);
            }
            dot[u] = d[0] + vjred::lane_xor<1>(d[1]);
            dot[u] += vjred::lane_xor<2>(d[2] + vjred::lane_xor<1>(d[3]));
        }
        vjred::step<4,16,4>(dot, lane);
        vjred::step<8,16,8>(dot, lane);
        dot[0] += vjred::lane_xor<16>(dot[0]);
        dot[0] += vjred::lane_xor<32>(dot[0]);
        if (lane < 16 && i + token < R.n)
            dest[(lane & 3u) * kDenseScoreStride + i + token] = dot[0] * (f16_bits_to_f32(uint16_t(scale)) * .0625f);
    }
}

// Aligned one-KV / eight-query shard. A wave consumes one complete or
// padded group of four. Issue weights independently of head and tail tests.
// Keep the original 32 partial sums and their exact order of addition.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_fixed_values(const AttnSplitKA ka) {
    constexpr uint32_t Heads = 8, G = 16, P = kAttnParts / G;
    static_assert(kAttnParts == 32 && kDenseScoreStride % 4 == 0);
    __shared__ float s_total[Heads][64];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u, w = Q4_UNIFORM(threadIdx.x >> 6);
    const uint32_t c = blockIdx.x * 64u + lane, row = m * Heads;
    const auto R = reuse_attn_row(a, m);
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint8_t* v = VJ_GLOBAL_PTR(const uint8_t, a.v_cache) + uint64_t(sid) * a.max_seq * kPackValue;
    const Srd buf = make_srd(v, a.max_seq * kPackValue);
    const float* weights = VJ_GLOBAL_PTR(const float, ka.scores) + row * kDenseScoreStride;
    float part[P][Heads];
#pragma unroll
    for (uint32_t p = 0; p < P; ++p) {
#pragma unroll
        for (uint32_t h = 0; h < Heads; ++h) part[p][h] = 0.f;
#pragma unroll 1
        for (uint32_t i = (w * P + p) * 4u; i < R.n; i += 4u * kAttnParts) {
            const uint32_t t = R.token(i);
            float d[4];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                // The weight pass zeroed the last group's unused weights.
                const uint32_t offset = (t + (i + u < R.n ? u : 0u)) * kPackValue;
                const uint32_t code = buf_ld<uint8_t>(buf, offset + (c >> 1));
                const uint16_t scale = buf_ld<uint16_t>(buf, offset + 128u + 2u * (c >> 5));
                d[u] = float(int32_t(code << (c & 1u ? 24u : 28u)) >> 28) * f16_bits_to_f32(scale);
            }
#pragma unroll
            for (uint32_t h = 0; h < Heads; ++h) {
                const float* e = weights + h * kDenseScoreStride + i;
                float x = part[p][h];
#pragma unroll
                for (uint32_t u = 0; u < 4; ++u) x = fmaf(e[u], d[u], x);
                part[p][h] = x;
            }
        }
    }
#pragma unroll 1
    for (uint32_t g = 0; g < G; ++g) {
        if (w == g) {
#pragma unroll
            for (uint32_t h = 0; h < Heads; ++h) {
                float x = g ? s_total[h][lane] : 0.f;
#pragma unroll
                for (uint32_t p = 0; p < P; ++p) x += part[p][h];
                s_total[h][lane] = x;
            }
        }
        __syncthreads();
    }
    if (w >= Heads) return;
    const uint32_t r = row + w, out = r * 256u + c;
    const float gate = VJ_GLOBAL_PTR(const float, a.q_gate)[r * 512u + 256u + c];
    quant32_halfwave((s_total[w][lane] / VJ_GLOBAL_PTR(const float, ka.partial)[r]) * sigmoid_dev(gate), VJ_GLOBAL_PTR(int8_t, a.out_xq) + out,
                     (lane & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd) + (out >> 5), (lane & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs) + (out >> 5));
}

// Plane-permuted query: lane l stores head h^(l&3) in slot h. Thus
// the first two levels of the usual XOR-reduction need no lane-wise mux.
// Keys stay contiguous, with one bounded SRD and constant record offsets.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void VJ_Q4_QSA_SYMBOL(vj_q4_index_plane)(const AttnSplitKA ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u, w = lane & 31u;
    const uint32_t nb = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2;
    const uint32_t first = blockIdx.x * 64u + Q4_UNIFORM(threadIdx.x >> 6) * 16u;
    if (nb <= (a.idx_budget >> 2) || first >= nb) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint8_t* src = VJ_GLOBAL_PTR(const uint8_t, a.idx_k_pool) + (uint64_t(sid) * (a.max_seq >> 2) + first) * kPackIdx;
    const float* iq = VJ_GLOBAL_PTR(const float, a.idx_qk) + m * 640u + w * 4u;
    float* out = VJ_GLOBAL_PTR(float, ka.partial) + m * kQsaMaxBlocks;
    float q[4][4];
#pragma unroll
    for (uint32_t h=0; h<4; ++h)
#pragma unroll
        for (uint32_t j=0; j<4; ++j) q[h][j] = iq[(h^(lane&3u))*128u+j];
    const uint32_t half0 = (lane >> 5)*4u, voff = half0*kPackIdx + w*4u;
#pragma unroll 1
    for (uint32_t i=0; i<16u && first+i<nb; i+=8u) {
        const Srd keys = make_srd(src + i*kPackIdx, (nb-first-i)*kPackIdx);
        uint32_t k[4];
#pragma unroll
        for (uint32_t u=0; u<4; ++u) {
#ifdef Q4_EMU
            if (first+i+half0+u>=nb) { k[u]=0; continue; } // host SRD has no limit
#endif
            // Keep the entire relative address in the bounds-checked offset.
            k[u] = buf_ld<uint32_t>(keys,voff+u*kPackIdx);
        }
        Q4_SCHED_BARRIER();
        float dot[16];
#pragma unroll
        for (uint32_t u=0; u<4; ++u)
#pragma unroll
            for (uint32_t h=0; h<4; ++h) {
                float d = q[h][0] * float(int8_t(k[u]));
                d = fmaf(q[h][1], float(int8_t(k[u] >> 8)), d);
                d = fmaf(q[h][2], float(int8_t(k[u] >> 16)), d);
                dot[u*4u+h] = fmaf(q[h][3], float(int32_t(k[u]) >> 24), d);
            }
#pragma unroll
        for (uint32_t j=0; j<8; ++j) dot[j] = dot[j*2] + vjred::lane_xor<1>(dot[j*2+1]);
#pragma unroll
        for (uint32_t j=0; j<4; ++j) dot[j] = dot[j*2] + vjred::lane_xor<2>(dot[j*2+1]);
        vjred::step<4,16,4>(dot,lane);
        vjred::step<8,16,8>(dot,lane);
        dot[0] += vjred::lane_xor<16>(dot[0]);
        const float v0 = fmaxf(dot[0],0.f), v1 = vjred::lane_xor<1>(v0), v2 = vjred::lane_xor<2>(v0), v3 = vjred::lane_xor<2>(v1);
        const uint32_t b = i+half0+((lane & 15u)>>2);
        if (!(lane&19u) && first+b < nb) {
            const uint32_t scale = buf_ld<uint32_t>(keys,(b-i)*kPackIdx+128u);
            out[first+b] = (v0+v1+v2+v3) * (f16_bits_to_f32(uint16_t(scale))*0.0883883476f);
        }
    }
}

// Two output rows per wave: halve the LDS reads of the 4x512 activation tile.
// Every card updates every pooled key. Only its assigned slice needs the
// query. Unused query slots are cleared so the subsequent normalizer is safe.
extern "C" __global__ __launch_bounds__(256) void vj_q4_local_project(IndexProjectKA a) {
    constexpr uint32_t Waves = 4;
    __shared__ float4 z[1024];
    const uint32_t tid = threadIdx.x, wave = Q4_UNIFORM(tid >> 6), lane = tid & 63u;
    // 8 outputs per group, so 16 groups per K tile and 64 per Q tile.
    const uint32_t key_groups = ((a.m + 3u) / 4u) * 16u;
    const bool key = blockIdx.x < key_groups;
    const uint32_t bx = key ? blockIdx.x : blockIdx.x - key_groups;
    const uint32_t row = (key ? bx % 16u : bx % 64u) * 8u + wave;
    const uint32_t m0 = key ? (bx / 16u) * 4u : a.first + (bx / 64u) * 4u;
    const uint32_t m1 = key ? a.m : a.first + a.count;
    const auto src = VJ_GLOBAL_PTR(const float, a.x);
    const Srd weights = make_srd(VJ_GLOBAL_PTR(const void, key ? a.k : a.q), (key ? 128u : 512u) * 4096u);
    float acc[2][4]{};
#pragma unroll 1
    for (uint32_t t = 0; t < 4; ++t) {
        const auto x = buf_ld<uint4>(weights, lane * 16u, row * 4096u + t * 1024u);
        const auto y = buf_ld<uint4>(weights, lane * 16u, (row + Waves) * 4096u + t * 1024u);
        // Alternate two LDS tiles: the next barrier also protects the old reader.
        const uint32_t off = (t & 1) * 512u;
#pragma unroll
        for (uint32_t k = 0; k < 8 / Waves; ++k) {
            const uint32_t tid0 = tid + k * 64u * Waves;
            const uint32_t idx = (m0 + (tid0 >> 7) < m1) ? (m0 + (tid0 >> 7)) : m0;
            z[off + tid0] = *reinterpret_cast<const float4*>(src + idx * 2048u + t * 512u + (tid0 & 127u) * 4u);
        }
        __syncthreads();
        const uint32_t wd[2][4] = {{x.x, x.y, x.z, x.w}, {y.x, y.y, y.z, y.w}};
#pragma unroll
        for (uint32_t m = 0; m < 4; ++m) {
            const float4 xa = z[off + m * 128u + 2 * lane], xb = z[off + m * 128u + 2 * lane + 1];
            const float xf[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j)
#pragma unroll
                for (uint32_t o = 0; o < 2; ++o) {
                    acc[o][m] = fmaf(bf16_bits_to_f32(uint16_t(wd[o][j])), xf[2 * j], acc[o][m]);
                    acc[o][m] = fmaf(bf16_bits_to_f32(uint16_t(wd[o][j] >> 16)), xf[2 * j + 1], acc[o][m]);
                }
            Q4_SCHED_BARRIER();
        }
    }
    float* dest = VJ_GLOBAL_PTR(float, a.y);
#pragma unroll
    for (uint32_t o = 0; o < 2; ++o) {
        vjred::sum<4>(acc[o], 64, lane);
        if (lane < 4 && m0 + lane < m1) {
            float* v = dest + (m0 + lane) * 640u;
            v[row + o * Waves + (key ? 512u : 0u)] = acc[o][0];
            if (key && (m0 + lane < a.first || m0 + lane >= a.first + a.count)) reinterpret_cast<float4*>(v)[row + o * Waves] = float4{};
        }
    }
}

__device__ __forceinline__ uint32_t cut_scan(uint32_t count, uint32_t* waves) {
    const uint32_t t = threadIdx.x, w = Q4_UNIFORM(t >> 6);
    uint32_t before = 0;
#pragma unroll
    for (uint32_t bit = 1; bit < 64; bit <<= 1) {
        const uint32_t peer = __shfl_xor(count, bit, 64);
        if (t & bit) before += peer;
        count += peer;
    }
    if (!(t & 63u)) waves[w] = count;
    __syncthreads();
    // Each group of 16 lanes sums the preceding waves. Counts <= 32768
    // are exact in fp32, so DPP can replace the serial LDS prefix loop.
    const uint32_t j = t & 15u;
    float x = vjred::sum8_dpp(j < w ? float(waves[j]) : 0.f);
    x += vjred::lane_xor<8>(x);
    return before + uint32_t(x);
}

// A normal cut uses 11+11+6 bits after clipping the exponent range.
// A clipped cutoff restarts at the full radix. When the complete cutoff
// bin fits, the remaining bits cannot change the selected set.
extern "C" __global__ __launch_bounds__(1024) void VJ_Q4_QSA_SYMBOL(vj_q4_select_cut)(const AttnSplitKA ka) {
    static_assert(kQsaMaxBlocks <= kFullQHeads * kAttnParts * 256u);
    __shared__ uint32_t hist[2048], waves[6][16], cut[4], left[4], all[4];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.x, t = threadIdx.x, k = a.idx_budget >> 2;
    const uint32_t nb = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2;
    if (nb <= k || !k) return;
    const float* sc = VJ_GLOBAL_PTR(const float, ka.partial) + m * kQsaMaxBlocks;
    uint32_t prefix = 0, rank = k, mask = 0;
    bool restart = false;
#pragma unroll 1
    for (uint32_t pass = 0; pass < 4; ++pass) {
        const bool window = !restart;
        const uint32_t stage = pass - uint32_t(restart);
        const uint32_t shift = window ? (pass == 0 ? 17u : pass == 1 ? 6u : 0u) : 20u - stage * 10u;
        const uint32_t last = window ? (pass == 2 ? 63u : 2047u) : (stage ? 1023u : 2047u);
        constexpr uint32_t base = 120u * 64u; // six mantissa bits for biased exponents 120..151
        hist[t] = 0;
        hist[1024u + t] = 0;
        __syncthreads();
#pragma unroll 1
        for (uint32_t b = t * 4u; b < nb; b += 8192u) {
            const uint4 x = *reinterpret_cast<const uint4*>(sc + b); // the row has kQsaMaxBlocks places, a multiple of 4
            uint4 y{};
            if (b + 4096u < nb) y = *reinterpret_cast<const uint4*>(sc + b + 4096u);
            const uint32_t v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t at = b + (i & 3u) + (i >> 2) * 4096u;
                uint32_t bin = (v[i] >> shift) & last;
                if (pass == 0) {
                    const uint32_t high = v[i] >> 17;
                    bin = high < base ? 0 : high >= base + 2047 ? 2047 : high - base;
                }
                if (at < nb && (v[i] & mask) == prefix) atomicAdd(&hist[last - bin], 1u);
            }
        }
        __syncthreads();
        const uint32_t c0 = hist[2u * t], c1 = hist[2u * t + 1u], before = cut_scan(c0 + c1, waves[pass]);
        if (before < rank && rank <= before + c0 + c1) {
            const uint32_t second = rank > before + c0;
            cut[pass] = last - 2u * t - second;
            all[pass] = rank == before + c0 + (second ? c1 : 0u);
            left[pass] = rank - before - (second ? c0 : 0u);
        }
        __syncthreads();
        uint32_t bucket = cut[pass];
        if (pass == 0) {
            // Discard the candidate histogram entirely on either edge. No
            // change to rank, prefix or mask until the full-radix retry.
            if (bucket == 0 || bucket == 2047) {
                restart = true;
                continue;
            }
            bucket += base;
        }
        prefix |= bucket << shift;
        rank = left[pass];
        mask = ~0u << shift;
        if (!shift || all[pass]) break;
    }
#ifdef VJ_Q4_LONG_QSA
    if (nb > 32768u) {
        q4_long_emit<1024>(sc, nb, prefix, rank, VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m*k,
                           waves[4], waves[5], [](uint32_t n, uint32_t* w) { return cut_scan(n, w); });
        return;
    }
#endif
    uint32_t greater = 0, equal = 0;
#pragma unroll
    for (uint32_t i = 0; i < 32; i += 16) {
        if (t * 32u + i >= nb) break;
        uint4 q[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            q[j] = reinterpret_cast<const uint4*>(sc + t * 32u + i)[j];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t v[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const uint32_t bit = i + j * 4u + u;
                if (t * 32u + bit >= nb) continue;
                greater |= uint32_t(v[u] > prefix) << bit;
                equal |= uint32_t(v[u] == prefix) << bit;
            }
        }
    }
    uint32_t skip = cut_scan(__builtin_popcount(equal), waves[4]);
    for (uint32_t e = equal; e && skip < rank; ++skip, e &= e - 1u)
        greater |= e & -e;
    uint32_t at = cut_scan(__builtin_popcount(greater), waves[5]);
    uint32_t* dst = VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m * k;
    for (uint32_t g = greater; g; g &= g - 1u)
        dst[at++] = t * 32u + __builtin_ctz(g);
}

// Keep exactly the multiply, round, then FMA of the original recurrence.
__device__ __forceinline__ float4 gdn_apply(float4 s, float4 k, float delta, float decay) {
    return {fmaf(delta, k.x, s.x * decay), fmaf(delta, k.y, s.y * decay),
            fmaf(delta, k.z, s.z * decay), fmaf(delta, k.w, s.w * decay)};
}

// Plain decode, one group per (head, chat). Same convolution and sum trees
// as vj_q4_gdn_stage_gate. Advance the logical state every token, write the
// entire matrix only every fourth visit. Stagger the write over heads.
template<bool Fast>
__device__ __forceinline__ void gdn_defer_impl(const GdnReplayKA& ka) {
    const auto& a = ka.a;
    __shared__ float factor[2];
    __shared__ float previous[kGdnLength], delta_out[128];
    __shared__ float gate[128], norm[128], q[128], k[128], v[128], out[128], part[4];
    const uint32_t tid = threadIdx.x, hv = blockIdx.x, m = blockIdx.y, hk = hv >> 1;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    const uint64_t head = uint64_t(sid) * a.v_heads + hv;
    float* record = VJ_GLOBAL_PTR(float, ka.saved) + head * kGdnLength;
    uint32_t* tag = reinterpret_cast<uint32_t*>(record + 257);
    const uint32_t token = *tag;
    const uint32_t n = pos && (token >> 2) == pos ? token & 3u : 0u;
    const bool commit = ((pos + hv) & 3u) == 3u || n == 3u;
    if (tid < kGdnLength) previous[tid] = record[tid];

    // Request the first state row alongside convolution. Leave the second
    // until its own iteration to fit two 1024-thread groups on each CU.
    const uint32_t r = tid >> 4, c = tid & 15u;
    float4* base = VJ_GLOBAL_PTR(float4, a.ssm_state) + head * 4096u + r * 32u + c;
    float4 a0{}, a1{};
    if constexpr (Fast) {
        a0 = base[0]; a1 = base[16];
        Q4_SCHED_BARRIER();
    }
    const uint32_t k_off = a.qk_heads * 128u, v_off = 2u * k_off;
    const float* cw_all = VJ_GLOBAL_PTR(const float, a.conv_w);
    const float* qkv = VJ_GLOBAL_PTR(const float, a.qkv) + uint64_t(m) * a.qkv_stride;
    float* history = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid) * 4u * a.conv_dim;
    auto conv = [&](uint32_t c, bool write) {
        const float* cw = cw_all + uint64_t(c) * 4u;
        const float h0 = history[((pos + 1u) & 3u) * a.conv_dim + c];
        const float h1 = history[((pos + 2u) & 3u) * a.conv_dim + c];
        const float h2 = history[((pos + 3u) & 3u) * a.conv_dim + c];
        const float x = qkv[c];
        const float y = silu_dev(fmaf(cw[3], x, fmaf(cw[2], h2, fmaf(cw[1], h1, cw[0] * h0))));
        if (write) history[(pos & 3u) * a.conv_dim + c] = x;
        return y;
    };
    const uint32_t l = tid & 127u;
    const bool is_k = tid >= 128u;
    float y = 0.f;
    if (tid < 256u) {
        y = conv((is_k ? k_off : 0u) + hk * 128u + l, !(hv & 1u));
        const float ss = vjred::sum64_dpp(y * y);
        if (!(tid & 63u)) part[tid >> 6] = ss;
    } else if (tid < 384u) {
        v[l] = conv(v_off + hv * 128u + l, true);
    } else if (tid < 512u) {
        const float z = VJ_GLOBAL_PTR(const float, a.z)[m * a.z_stride + hv * 128u + l];
        norm[l] = VJ_GLOBAL_PTR(const float, a.ssm_norm)[l];
        gate[l] = sigmoid_dev(z);
    }
    auto factors = [&](float& beta, float& decay) {
        const float bias = VJ_GLOBAL_PTR(const float, a.dt_bias)[hv];
        const float coeff = VJ_GLOBAL_PTR(const float, a.ssm_a)[hv];
        beta = sigmoid_dev(VJ_GLOBAL_PTR(const float, a.beta_in)[uint64_t(m) * a.v_heads + hv]);
        decay = expf(coeff * softplus_dev(VJ_GLOBAL_PTR(const float, a.alpha)[uint64_t(m) * a.v_heads + hv] + bias));
    };
    if constexpr (Fast) {
        // Both factors are identical for the entire head. An idle lane
        // computes them once before the existing publication barrier.
        if (tid == 512u) {
            float b, d;
            factors(b, d);
            factor[0] = b; factor[1] = d;
        }
    }
    __syncthreads();
    if (tid < 256u) {
        const float inv = is_k ? rsqrtf(part[2] + part[3] + a.eps) : rsqrtf(part[0] + part[1] + a.eps);
        if (is_k) k[l] = y * inv;
        else q[l] = y * inv;
    }

    float beta, decay;
    if constexpr (Fast) {
        beta = factor[0]; decay = factor[1];
    } else {
        factors(beta, decay);
        a0 = base[0]; a1 = base[16];
        Q4_SCHED_BARRIER();
    }
    float4 b0{}, b1{};
    __syncthreads();
    float4 k0{}, k1{};
    if constexpr (!Fast) {
        k0 = reinterpret_cast<const float4*>(k)[c]; k1 = reinterpret_cast<const float4*>(k)[16 + c];
    }
#pragma unroll
    for (uint32_t vt = 0; vt < 2; ++vt) {
        const uint32_t vi = (vt << 6) + r;
        float4 s0 = vt ? (Fast ? base[2048] : b0) : a0;
        float4 s1 = vt ? (Fast ? base[2064] : b1) : a1;
        Q4_SCHED_BARRIER();
#pragma unroll 1
        for (uint32_t p = 0; p < n; ++p) {
            const float* prior = previous + p * kGdnRecord;
            const float4* pk = reinterpret_cast<const float4*>(prior);
            s0 = gdn_apply(s0, pk[c], prior[128 + vi], prior[256]);
            s1 = gdn_apply(s1, pk[16 + c], prior[128 + vi], prior[256]);
        }
        Q4_SCHED_BARRIER();
        uint32_t col = c;
        if constexpr (Fast) {
#ifndef Q4_EMU
            asm("" : "+v"(col)); // avoid carrying k and q through the replay loop
#endif
            k0 = reinterpret_cast<const float4*>(k)[col]; k1 = reinterpret_cast<const float4*>(k)[16 + col];
        }
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
        vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
        vp = sum16_dpp(vp);
        if (!Fast && !vt) {
            Q4_SCHED_BARRIER();
            b0 = base[2048]; b1 = base[2064];
        }
        const float delta = (v[vi] - vp) * beta;
        s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
        s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
        s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
        s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        if (commit) {
            base[vt * 2048] = s0; base[vt * 2048 + 16] = s1;
        } else if (!c) delta_out[vi] = delta;
        Q4_SCHED_BARRIER();
        const float4 q0 = reinterpret_cast<const float4*>(q)[col], q1 = reinterpret_cast<const float4*>(q)[16 + col];
        float ov = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
        ov = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, ov))));
        ov = sum16_dpp(ov);
        if (!c) out[vi] = ov * 0.0883883476f;
        Q4_SCHED_BARRIER();
    }
    __syncthreads();
    if (!commit) {
        float* dst = record + n * kGdnRecord;
        if (tid < 128) dst[tid] = k[tid];
        else if (tid < 256) dst[tid] = delta_out[tid-128];
        else if (tid == 256) dst[256] = decay;
    }
    if (!tid) *tag = commit ? 0u : ((pos + 1u) << 2) | (n + 1u);
    const float ov = tid < 128 ? out[tid] : 0.f;
    const float ss = vjred::sum64_dpp(ov * ov);
    if (!tid || tid == 64) part[tid >> 6] = ss;
    __syncthreads();
    if (tid < 128) {
        const float inv = rsqrtf((part[0] + part[1]) * (1.f / 128.f) + a.eps);
        const float value = (ov * inv * norm[tid]) * gate[tid];
        const uint64_t off = (uint64_t(m) * a.v_heads + hv) * 128u + tid;
        quant32_halfwave(value, VJ_GLOBAL_PTR(int8_t, a.out_xq) + off,
                         (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd) + (off >> 5),
                         (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs) + (off >> 5));
    }
}

extern "C" __global__ __launch_bounds__(1024) void vj_q4_gdn_defer(const GdnReplayKA ka) { gdn_defer_impl<false>(ka); }
extern "C" __global__ __launch_bounds__(1024)
#ifndef Q4_EMU
__attribute__((amdgpu_waves_per_eu(8)))
#endif
void vj_q4_gdn_fast(const GdnReplayKA ka) { gdn_defer_impl<true>(ka); }

// Materialize before falling back to verify, prefill, a small batch or
// ordinary decoding. A single packet covers all layers of this rank.
extern "C" __global__ __launch_bounds__(256) void vj_q4_state_drain(GdnFlushKA a) {
    __shared__ uint32_t work[4];
    const uint32_t w = Q4_UNIFORM(threadIdx.x >> 6), lane = threadIdx.x & 63u;
    const uint32_t hv = blockIdx.x * 4u + w, layer = blockIdx.z;
    const uint32_t row = VJ_GLOBAL_PTR(const uint32_t, a.starts)[blockIdx.y];
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.ids)[row];
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[row];
    const uint64_t head = uint64_t(sid) * a.heads + hv;
    const uint64_t slot = (uint64_t(layer) * a.slots * a.heads + head) * kGdnLength;
    if (!lane) {
        uint32_t n = 0;
        if (hv < a.heads) {
            uint32_t* tag = VJ_GLOBAL_PTR(uint32_t, a.saved) + slot + 257;
            const uint32_t token = *tag;
            if (token) *tag = 0;
            if (pos && (token >> 2) == pos) n = token & 3u;
        }
        work[w] = n;
    }
    __syncthreads();
    const uint32_t n = work[w];
    if (!n) return;
    const uint64_t start = VJ_GLOBAL_PTR(const uint64_t, a.ssm_table)[layer];
    float4* base = VJ_GLOBAL_PTR(float4, start) + head * 4096u;
    const float* info = VJ_GLOBAL_PTR(const float, a.saved) + slot;
#pragma unroll 4
    for (uint32_t i = lane; i < 4096; i += 64u) {
        float4 s = base[i];
#pragma unroll 1
        for (uint32_t p = 0; p < n; ++p) {
            const float* rec = info + p * kGdnRecord;
            s = gdn_apply(s, reinterpret_cast<const float4*>(rec)[i & 31u], rec[128 + (i >> 5)], rec[256]);
        }
        base[i] = s;
    }
}

#include "ops/kernels/q4/q4_attn_tiles.hiph"
