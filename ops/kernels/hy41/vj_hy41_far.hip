// SPDX-License-Identifier: AGPL-3.0-only
// Packed sparse cache of Hy4.1 Flash from position 2048 on (core/hy41_far.hpp): pack fresh rows, unpack the chosen pools for the attention core.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_far.hpp"
#include "ops/kernels/hy41/vj_hy41_far_screen.hiph"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
typedef uint32_t w2 __attribute__((ext_vector_type(2), aligned(4)));
DI _Float16 half_of(uint32_t u) { return __builtin_bit_cast(_Float16, uint16_t(u)); }
DI uint32_t bits_of(float x) { return __builtin_bit_cast(uint16_t, _Float16(x)); }
}  // namespace

// Wave w takes the value groups w, w + 4, w + 8 of the nine; its lanes the 64 values of a group.
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_far_pack(far::PackKA a) {
    const uint32_t t = __builtin_amdgcn_workitem_id_x(), lane = t & 63u, w = __builtin_amdgcn_readfirstlane(t >> 6), g = __builtin_amdgcn_workgroup_id_x();
    const uint32_t first = a.pos % kPool, lo = g ? 0u : first, end = first + a.rows - g * kPool, hi = end < kPool ? end : kPool, tile = ((a.pos - a.row) % kPool + a.row) / kPool + g;
    if (g * kPool >= first + a.rows) return;
    const uint64_t rec = a.packed + uint64_t(a.pos / kPool + g - far::kFirstPool) * far::record(a.format), from = a.stage + tile * far::kTileBytes;
    uint32_t keep = 0;                                       // bytes of the rows that are not ours
    UN for (uint32_t r = 0; r < kPool; r++) if (r < lo || r >= hi) keep |= 255u << (8u * r);
    #pragma unroll 1
    for (uint32_t c = w; c < far::kGroups; c += 4u) {
        const uint32_t v = c * 64u + lane;
        const w2 raw = ld<w2>(from + v * 8ull);
        const bool six = a.format != far::kFar8 && c < 8u, five = six && a.format == far::kFar5;
        const float top = five ? 15.f : six ? 31.f : 127.f;
        uint32_t q = 0;
        UN for (uint32_t r = 0; r < kPool; r++) {
            const float x = float(half_of((r < 2u ? raw.x : raw.y) >> (16u * (r & 1u))));
            const uint32_t s = bits_of(wave_max(__builtin_fabsf(x)) / top);
            const float scale = float(half_of(s));
            float y = s ? __builtin_rintf(x / scale) : 0.f;
            y = fminf(top, fmaxf(-top, y));
            q |= (uint32_t(int32_t(y) + (five ? 16 : six ? 32 : 0)) & 255u) << (8u * r);
            if (lane == 0u && !(keep >> (8u * r) & 1u)) gp<uint16_t>(rec + far::body(a.format))[c * kPool + r] = uint16_t(s);
        }
        if (five) {                                          // the even lanes write the high bits of two values, so that no two lanes share a byte
            const G<uint16_t> low = gp<uint16_t>(rec) + v;
            uint32_t l = 0, h = 0, kl = 0, kh = 0;
            UN for (uint32_t r = 0; r < kPool; r++) {
                const uint32_t b = q >> (8u * r) & 31u;
                if (keep >> (8u * r) & 1u) kl |= 15u << (4u * r), kh |= 17u << r; else l |= (b & 15u) << (4u * r), h |= (b >> 4) << r;
            }
            *low = uint16_t((*low & kl) | l);
            h |= vjlane::xr<1>(h) << 4;
            if (!(lane & 1u)) { const G<uint8_t> high = gp<uint8_t>(rec + kKvRank * 2ull) + (v >> 1); *high = uint8_t((*high & kh) | h); }
        } else if (six) {
            const G<uint16_t> low = gp<uint16_t>(rec) + v;
            const G<uint8_t> high = gp<uint8_t>(rec + kKvRank * 2ull) + v;
            uint32_t l = 0, h = 0, kl = 0, kh = 0;
            UN for (uint32_t r = 0; r < kPool; r++) {
                const uint32_t b = q >> (8u * r) & 63u;
                if (keep >> (8u * r) & 1u) kl |= 15u << (4u * r), kh |= 3u << (2u * r); else l |= (b & 15u) << (4u * r), h |= (b >> 4) << (2u * r);
            }
            *low = uint16_t((*low & kl) | l), *high = uint8_t((*high & kh) | h);
        } else {
            const G<uint32_t> at = gp<uint32_t>(rec + (a.format == far::kFar8 ? v * 4ull : far::rotary_at(a.format) + (v - kKvRank) * 4ull));
            *at = (*at & keep) | (q & ~keep);
        }
    }
}

// Each wave copies two of the 512 pools, 64 values a lane step.
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_far_gather(far::GatherKA a) {
    const uint32_t t = __builtin_amdgcn_workitem_id_x(), lane = t & 63u, w = __builtin_amdgcn_readfirstlane(t >> 6), g = __builtin_amdgcn_workgroup_id_x();
    #pragma unroll 1
    for (uint32_t i = g * 8u + w * 2u, e = 0; e < 2u; e++) {
        const uint32_t pool = sc<uint32_t>(a.sel + (i + e) * 4ull);
        const uint64_t to = a.region + (i + e) * far::kTileBytes;
        if (pool < far::kFirstPool) {
            const uint64_t from = a.home + pool * far::kTileBytes;
            w2 x[far::kGroups];
            UN for (uint32_t c = 0; c < far::kGroups; c++) x[c] = ld<w2>(from + (c * 64u + lane) * 8ull);
            __builtin_amdgcn_sched_barrier(0);
            UN for (uint32_t c = 0; c < far::kGroups; c++) gp<w2>(to)[c * 64u + lane] = x[c];
            continue;
        }
        const uint64_t rec = a.packed + uint64_t(pool - far::kFirstPool) * far::record(a.format), scales = rec + far::body(a.format);
        uint32_t q[far::kGroups];
        if (a.format == far::kFar5) {
            uint32_t l[8], h[8];
            UN for (uint32_t c = 0; c < 8u; c++) l[c] = gp<const uint16_t>(rec)[c * 64u + lane], h[c] = gp<const uint8_t>(rec + kKvRank * 2ull)[c * 32u + (lane >> 1)];
            q[8] = gp<const uint32_t>(rec + far::rotary_at(far::kFar5))[lane];
            UN for (uint32_t c = 0; c < 8u; c++) {
                uint32_t b = 0;
                UN for (uint32_t r = 0; r < kPool; r++) b |= (((l[c] >> (4u * r) & 15u) | (h[c] >> (r + 4u * (lane & 1u)) & 1u) << 4) - 16u & 255u) << (8u * r);
                q[c] = b;
            }
        } else if (a.format == far::kFar6) {
            uint32_t l[8], h[8];
            UN for (uint32_t c = 0; c < 8u; c++) l[c] = gp<const uint16_t>(rec)[c * 64u + lane], h[c] = gp<const uint8_t>(rec + kKvRank * 2ull)[c * 64u + lane];
            q[8] = gp<const uint32_t>(rec + kKvRank * 3ull)[lane];
            UN for (uint32_t c = 0; c < 8u; c++) {
                uint32_t b = 0;
                UN for (uint32_t r = 0; r < kPool; r++) b |= (((l[c] >> (4u * r) & 15u) | (h[c] >> (2u * r) & 3u) << 4) - 32u & 255u) << (8u * r);
                q[c] = b;
            }
        } else UN for (uint32_t c = 0; c < far::kGroups; c++) q[c] = gp<const uint32_t>(rec)[c * 64u + lane];
        UN for (uint32_t c = 0; c < far::kGroups; c++) {
            const w2 s = sc<w2>(scales + c * 8ull);
            const auto val = [&](uint32_t r) { return bits_of(float(int32_t(int8_t(q[c] >> (8u * r)))) * float(half_of((r < 2u ? s.x : s.y) >> (16u * (r & 1u))))); };
            gp<w2>(to)[c * 64u + lane] = w2{val(0) | val(1) << 16, val(2) | val(3) << 16};
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_far_store(far::StoreKA) {
    const Args<far::StoreKA> a;
    __shared__ float ik[4][128], part[4][4], pk[128];
    __shared__ _Float16 own[4][256];
    const uint32_t t = __builtin_amdgcn_workitem_id_x(), lane = t & 63u, w = __builtin_amdgcn_readfirstlane(t >> 6), c = t & 127u, pos = a->pos, rows = a->rows;
    const bool low = t < 128u;
    float x[4];
    UN for (uint32_t r = 0; r < 4u; r++) x[r] = low && r < rows ? gp<const float>(a->ik[r])[t] : 0.f;
    UN for (uint32_t r = 0; r < 4u; r++) { const float s = wave_sum(x[r] * x[r]); if (!lane) part[r][w] = s; }
    __syncthreads();
    const float kn = gp<const float>(a->k_norm)[c];
    UN for (uint32_t r = 0; r < 4u; r++) { const float inv = 1.f / __builtin_sqrtf((part[r][0] + part[r][1]) * (1.f / kIdxDim) + kRmsEps); if (low) ik[r][t] = x[r] * inv * kn; }
    __syncthreads();
    const uint64_t m = (low ? a->value : a->gate) + c * (kIdxDim * 4ull);
    float y[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 2
    for (uint32_t i = 0; i < kIdxDim / 4u; i++) { const f4 v = ld<f4>(m + 16u * i); UN for (uint32_t r = 0; r < 4u; r++) UN for (int j = 0; j < 4; j++) y[r] = __builtin_fmaf(v[j], ik[r][4u * i + j], y[r]); }
    const G<_Float16> ring = gp<_Float16>(a->raw);
    UN for (uint32_t r = 0; r < 4u; r++) if (r < rows) {
        const _Float16 h = _Float16(y[r]);
        own[r][t] = h, ring[(pos + r) % kRawRing * 256u + t] = h;
        if (a->reset[r] && t < a->nsync) gp<uint32_t>(a->reset[r])[t] = 0u;
    }
    const uint32_t e = kPool - 1u - pos % kPool;                                              // the row that completes a pool
    if (e >= rows || !far::holds_key(pos + e, a->card)) return;
    __syncthreads();
    float g[4], v[4], p = 0.f;
    UN for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t back = 3u - k;
        const auto at = [&](uint32_t col) { return e >= back ? float(own[e - back][col]) : float(ring[(pos + e - back) % kRawRing * 256u + col]); };
        v[k] = low ? at(c) : 0.f, g[k] = low ? at(128u + c) + gp<const float>(a->ape)[k * 128u + c] : 0.f;
    }
    if (low) {
        const float top = fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3])); float z = 0.f;
        UN for (uint32_t k = 0; k < 4u; k++) { const float f = __builtin_expf(g[k] - top); z += f, p += f * v[k]; }
        p /= z;
    }
    { const float s = wave_sum(p * p); if (!lane) part[0][w] = s; }
    __syncthreads();
    if (low) pk[t] = p * (1.f / __builtin_sqrtf((part[0][0] + part[0][1]) * (1.f / kIdxDim) + kRmsEps)) * gp<const float>(a->c_norm)[t];
    __syncthreads();
    float k = 0.f;
    if (low) {
        k = pk[t];
        if (t >= 64u) { const uint32_t b = t & ~1u; const G<const float> cs = gp<const float>(a->pool_rope[e]) + (b - 64u); k = t & 1u ? pk[b + 1u] * cs[0] + pk[b] * cs[1] : pk[b] * cs[0] - pk[b + 1u] * cs[1]; }
        gp<float>(a->keys)[uint64_t(key_row((pos + e) / kPool)) * kIdxDim + t] = k;
    }
    far_screen(a->screen + uint64_t(key_row((pos + e) / kPool)) * kScreenBytes, k, t, w, part, pk);
}
