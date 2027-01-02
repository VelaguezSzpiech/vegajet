// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1 draft collectives and embedding lookup (gfx906, 256 threads; pick 64 threads).
//   vj_hy41_draft_ar     card-order sum through 64-byte lines (15 values + check over all 60 bytes + tag)
//   vj_hy41_draft_pick   best token across the three cards' vocabulary shares (one line)
//   vj_hy41_draft_embed  FP32 row of the target's Q8_0 token_embd for the picked token
//   vj_hy41_draft_copy   word copy for step inputs
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft_gpu.hpp"

using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;

namespace {
typedef uint32_t U4 __attribute__((vector_size(16)));
#ifdef HY41_EMU
static __device__ __forceinline__ U4 nt_load(uint64_t p) { U4 u; __builtin_memcpy(&u, reinterpret_cast<const void*>(p), 16); return u; }
static __device__ __forceinline__ void nt_store(uint64_t p, U4 u) { __builtin_memcpy(reinterpret_cast<void*>(p), &u, 16); }
static __device__ __forceinline__ uint32_t nt_load_u32(uint64_t p) { uint32_t v; __builtin_memcpy(&v, reinterpret_cast<const void*>(p), 4); return v; }
static __device__ __forceinline__ void nt_store_u32(uint64_t p, uint32_t v) { __builtin_memcpy(reinterpret_cast<void*>(p), &v, 4); }
#else
using G4 = U4 __attribute__((address_space(1)))*;
static __device__ __forceinline__ U4 nt_load(uint64_t p) { return __builtin_nontemporal_load(reinterpret_cast<G4>(p)); }
static __device__ __forceinline__ void nt_store(uint64_t p, U4 u) { __builtin_nontemporal_store(u, reinterpret_cast<G4>(p)); }
static __device__ __forceinline__ uint32_t nt_load_u32(uint64_t p) { return __builtin_nontemporal_load(reinterpret_cast<G<uint32_t>>(p)); }
static __device__ __forceinline__ void nt_store_u32(uint64_t p, uint32_t v) { __builtin_nontemporal_store(v, reinterpret_cast<G<uint32_t>>(p)); }
#endif
static __device__ __forceinline__ bool failed(uint64_t status) { return status && nt_load_u32(status) != 0u; }
static __device__ __forceinline__ uint32_t fbits(float f) { return __builtin_bit_cast(uint32_t, f); }
static __device__ __forceinline__ float bitsf(uint32_t u) { return __builtin_bit_cast(float, u); }

// XOR of the four quarters' values, same result in all four lanes of a quad (lanes 4i..4i+3).
static __device__ __forceinline__ uint32_t quad_xor(uint32_t v) {
    v ^= __shfl_xor(v, 1u);
    v ^= __shfl_xor(v, 2u);
    return v;
}
// All 64 lanes of a wave call this with the same count: returns the wave-wide AND in every lane.
static __device__ __forceinline__ bool wave_and(bool ok) {
    uint32_t v = ok ? 1u : 0u;
UNROLL
    for (uint32_t d = 1u; d < 64u; d <<= 1) v &= __shfl_xor(v, d);
    return v != 0u;
}
// This lane's quarter (4 words) of a line: check over all 15 words and the tag lives in word 15.
// Every one of the four lanes of a quad must take part (same shfl count); returns true in all four
// lanes iff check == line_check(payload, tag), so a line in any order or mix of old/new is refused.
static __device__ __forceinline__ bool line_valid(uint32_t q, const U4& u, uint32_t tag) {
    uint32_t h = draft_line_part(q, u[0], u[1], u[2], q == 3u ? 0u : u[3]);
    if (q == 3u) h ^= u[3] ^ draft_line_tag(tag);
    return quad_xor(h) == 0u;
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_ar(DraftSumKA a) {
    const uint32_t tid = threadIdx.x, q = tid & 3u;
    const uint32_t line = blockIdx.x * 64u + (tid >> 2u);
    const uint32_t nlines = (a.n + kDraftLineValues - 1u) / kDraftLineValues;
    const bool active = line < nlines;
    if (failed(a.status)) {
        // Failure exit leaves valid values for later launches (weight 0), never stale data.
        if (active) {
            const uint32_t base = line * kDraftLineValues + q * 4u;
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t idx = base + k;
                if (idx < a.n && !(q == 3u && k == 3u)) gp<float>(a.values)[idx] = 0.0f;
            }
        }
        return;
    }
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    // Sender: pack own quarter, compute the line check across the 4 lanes, write to peers.
    uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
    if (active) {
        const uint32_t base = line * kDraftLineValues + q * 4u;
        auto val = [&](uint32_t idx) -> uint32_t { return idx < a.n ? fbits(gp<const float>(a.values)[idx]) : 0u; };
        if (q < 3u) { z0 = val(base); z1 = val(base + 1u); z2 = val(base + 2u); z3 = val(base + 3u); }
        else { z0 = val(base); z1 = val(base + 1u); z2 = val(base + 2u); z3 = 0u; }
    }
    const uint32_t all = quad_xor(draft_line_part(q, z0, z1, z2, q == 3u ? 0u : z3));
    if (q == 3u) z3 = all ^ draft_line_tag(a.tag);
    if (active) {
        U4 u; u[0] = z0; u[1] = z1; u[2] = z2; u[3] = z3;
        const uint64_t at = uint64_t(line) * kDraftLineBytes + uint64_t(q) * 16u;
        if (a.tx[p0]) nt_store(a.tx[p0] + at, u);
        if (a.tx[p1]) nt_store(a.tx[p1] + at, u);
    }
    // Receiver: wait for both peers' lines, then sum the 15 values in card order.
    U4 u{}, w{};
#ifndef HY41_EMU
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
#endif
    for (;;) {
        bool valid;
        if (active) {
            const uint64_t at = uint64_t(line) * kDraftLineBytes + uint64_t(q) * 16u;
            u = nt_load(a.rx[p0] + at);
            w = nt_load(a.rx[p1] + at);
            const bool vu = line_valid(q, u, a.tag), vw = line_valid(q, w, a.tag);
            valid = vu && vw;
        } else {
            U4 z{}; z[0] = z[1] = z[2] = z[3] = 0u;
            line_valid(q, z, a.tag); line_valid(q, z, a.tag);
            valid = true;
        }
        if (wave_and(valid)) break;
#ifdef HY41_EMU
        if (a.status) nt_store_u32(a.status, 1u);
        if (active) {
            const uint32_t base = line * kDraftLineValues + q * 4u;
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t idx = base + k;
                if (idx < a.n && !(q == 3u && k == 3u)) gp<float>(a.values)[idx] = 0.0f;
            }
        }
        return;
#else
        const bool time_ok = __builtin_amdgcn_s_memrealtime() - start <= 5000000ull;
        if (!wave_and(time_ok)) {
            if (active && a.status) nt_store_u32(a.status, 1u);
            if (active) {
                const uint32_t base = line * kDraftLineValues + q * 4u;
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t idx = base + k;
                    if (idx < a.n && !(q == 3u && k == 3u)) gp<float>(a.values)[idx] = 0.0f;
                }
            }
            return;
        }
#endif
    }
    if (active) {
        const uint32_t base = line * kDraftLineValues + q * 4u;
        float sc = 1.0f;
        if (a.scale) sc = gp<const float>(a.scale)[0];
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t idx = base + k;
            if (idx >= a.n || (q == 3u && k == 3u)) continue;
            const float own = gp<const float>(a.values)[idx];
            const float su = bitsf(u[k]), sw = bitsf(w[k]);
            const float s = me == 0u ? (own + su) + sw : me == 1u ? (su + own) + sw : (su + sw) + own;
            gp<float>(a.values)[idx] = s * sc;
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void vj_hy41_draft_pick(DraftPickKA a) {
    const uint32_t tid = threadIdx.x, q = tid & 3u;
    if (failed(a.status)) {
        if (tid == 0u) gp<uint32_t>(a.picked)[a.slot] = 0u;   // valid token 0 on failure exit
        return;
    }
    Best best{-INFINITY, kVocab};
    if (tid == 0u) {
        for (uint32_t i = 0; i < a.count; ++i) {
            const Best v = gp<const Best>(a.parts)[i];
            if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
        }
    }
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const bool active = tid < 4u;
    // Sender: lanes 0..3 write the four quarters of line 0 (word 0 value bits, word 1 id, rest 0).
    uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
    if (active && q == 0u) { z0 = fbits(best.value); z1 = best.id; }
    const uint32_t all = quad_xor(draft_line_part(q, z0, z1, z2, z3));
    if (active && q == 3u) z3 = all ^ draft_line_tag(a.tag);
    if (active) {
        U4 u; u[0] = z0; u[1] = z1; u[2] = z2; u[3] = z3;
        const uint64_t at = uint64_t(q) * 16u;
        if (a.tx[p0]) nt_store(a.tx[p0] + at, u);
        if (a.tx[p1]) nt_store(a.tx[p1] + at, u);
    }
    U4 u{}, w{};
#ifndef HY41_EMU
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
#endif
    for (;;) {
        bool valid;
        if (active) {
            u = nt_load(a.rx[p0] + uint64_t(q) * 16u);
            w = nt_load(a.rx[p1] + uint64_t(q) * 16u);
            const bool vu = line_valid(q, u, a.tag), vw = line_valid(q, w, a.tag);
            valid = vu && vw;
        } else {
            U4 z{}; z[0] = z[1] = z[2] = z[3] = 0u;
            line_valid(q, z, a.tag); line_valid(q, z, a.tag);
            valid = true;
        }
        if (wave_and(valid)) break;
#ifdef HY41_EMU
        if (tid == 0u) {
            if (a.status) nt_store_u32(a.status, 1u);
            gp<uint32_t>(a.picked)[a.slot] = 0u;
        }
        return;
#else
        const bool time_ok = __builtin_amdgcn_s_memrealtime() - start <= 5000000ull;
        if (!wave_and(time_ok)) {
            if (tid == 0u) {
                if (a.status) nt_store_u32(a.status, 1u);
                gp<uint32_t>(a.picked)[a.slot] = 0u;
            }
            return;
        }
#endif
    }
    if (tid == 0u) {
        const Best b0{bitsf(u[0]), u[1]}, b1{bitsf(w[0]), w[1]};
        for (uint32_t p = 0; p < 2u; ++p) {
            const Best v = p ? b1 : b0;
            if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
        }
        gp<uint32_t>(a.picked)[a.slot] = best.id;
    }
}

// Parallel local pick: 256 threads scan parts[count] with coalesced Best loads and a fixed-tree
// reduction (max value, lowest id is associative), then wave 0 runs the same line exchange as pick.
// Result bit-identical to vj_hy41_draft_pick; block 256.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_pickp(DraftPickKA a) {
    __shared__ Best red[256];
    const uint32_t tid = threadIdx.x;
    if (failed(a.status)) {
        if (tid == 0u) gp<uint32_t>(a.picked)[a.slot] = 0u;
        return;
    }
    Best best{-INFINITY, kVocab};
    for (uint32_t i = tid; i < a.count; i += 256u) {
        const Best v = gp<const Best>(a.parts)[i];
        if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
    }
    red[tid] = best;
    __syncthreads();
#pragma unroll
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const Best b = red[tid + s];
            if (b.value > red[tid].value || (b.value == red[tid].value && b.id < red[tid].id)) red[tid] = b;
        }
        __syncthreads();
    }
    if (tid >= 64u) return;
    best = red[0];
    const uint32_t q = tid & 3u;
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const bool active = tid < 4u;
    uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
    if (active && q == 0u) { z0 = fbits(best.value); z1 = best.id; }
    const uint32_t all = quad_xor(draft_line_part(q, z0, z1, z2, z3));
    if (active && q == 3u) z3 = all ^ draft_line_tag(a.tag);
    if (active) {
        U4 u; u[0] = z0; u[1] = z1; u[2] = z2; u[3] = z3;
        const uint64_t at = uint64_t(q) * 16u;
        if (a.tx[p0]) nt_store(a.tx[p0] + at, u);
        if (a.tx[p1]) nt_store(a.tx[p1] + at, u);
    }
    U4 u{}, w{};
#ifndef HY41_EMU
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
#endif
    for (;;) {
        bool valid;
        if (active) {
            u = nt_load(a.rx[p0] + uint64_t(q) * 16u);
            w = nt_load(a.rx[p1] + uint64_t(q) * 16u);
            const bool vu = line_valid(q, u, a.tag), vw = line_valid(q, w, a.tag);
            valid = vu && vw;
        } else {
            U4 z{}; z[0] = z[1] = z[2] = z[3] = 0u;
            line_valid(q, z, a.tag); line_valid(q, z, a.tag);
            valid = true;
        }
        if (wave_and(valid)) break;
#ifdef HY41_EMU
        if (tid == 0u) {
            if (a.status) nt_store_u32(a.status, 1u);
            gp<uint32_t>(a.picked)[a.slot] = 0u;
        }
        return;
#else
        const bool time_ok = __builtin_amdgcn_s_memrealtime() - start <= 5000000ull;
        if (!wave_and(time_ok)) {
            if (tid == 0u) {
                if (a.status) nt_store_u32(a.status, 1u);
                gp<uint32_t>(a.picked)[a.slot] = 0u;
            }
            return;
        }
#endif
    }
    if (tid == 0u) {
        const Best b0{bitsf(u[0]), u[1]}, b1{bitsf(w[0]), w[1]};
        for (uint32_t p = 0; p < 2u; ++p) {
            const Best v = p ? b1 : b0;
            if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
        }
        gp<uint32_t>(a.picked)[a.slot] = best.id;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_embed(DraftEmbedKA a) {
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    if (col >= kDim) return;
    uint32_t tok = a.slot ? gp<const uint32_t>(a.picked)[a.slot - 1u] : a.tok;
    if (tok >= kVocab) tok = 0u;                     // out of range cannot come from a pick; keep the row address in bounds
    const uint64_t row = uint64_t(tok) * kEmbRowBytes;
    const uint32_t blk = col / 32u, in = col % 32u;
    const uint64_t at = row + uint64_t(blk) * 34u;
    G<const uint8_t> p = gp<const uint8_t>(a.embd) + at;
    const uint16_t hb = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    const float scale = float(__builtin_bit_cast(_Float16, hb));
    const int8_t q = static_cast<int8_t>(p[2u + in]);
    gp<float>(a.dst)[col] = float(q) * scale;
}

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_copy(DraftCopyKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < a.words) gp<uint32_t>(a.dst)[i] = gp<uint32_t>(a.src)[i];
}

// ---- Old 16-byte cell exchange (baseline arm, unchanged arithmetic/protocol) ----
namespace {
static __device__ __forceinline__ bool cell_valid(const U4& c, uint32_t tag) { return c[3] == cell_check(c[0], c[1], c[2], tag); }
static __device__ __forceinline__ U4 make_cell(uint32_t a, uint32_t b, uint32_t c, uint32_t tag) {
    U4 u; u[0] = a, u[1] = b, u[2] = c, u[3] = cell_check(a, b, c, tag); return u;
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_ar_cell(DraftSumKA a) {
    const uint32_t cell = blockIdx.x * 256u + threadIdx.x, cells = (a.n + 2u) / 3u;
    if (cell >= cells) return;
    const uint32_t i0 = cell * 3u;
    if (failed(a.status)) {
        if (i0 < a.n) gp<float>(a.values)[i0] = 0.0f;
        if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = 0.0f;
        if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = 0.0f;
        return;
    }
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const float own0 = i0 < a.n ? gp<const float>(a.values)[i0] : 0.0f;
    const float own1 = i0 + 1u < a.n ? gp<const float>(a.values)[i0 + 1u] : 0.0f;
    const float own2 = i0 + 2u < a.n ? gp<const float>(a.values)[i0 + 2u] : 0.0f;
    const U4 cello = make_cell(fbits(own0), fbits(own1), fbits(own2), a.tag);
    if (a.tx[p0]) nt_store(a.tx[p0] + uint64_t(cell) * 16u, cello);
    if (a.tx[p1]) nt_store(a.tx[p1] + uint64_t(cell) * 16u, cello);
    U4 u, w;
#ifdef HY41_EMU
    u = nt_load(a.rx[p0] + uint64_t(cell) * 16u);
    w = nt_load(a.rx[p1] + uint64_t(cell) * 16u);
    if (!cell_valid(u, a.tag) || !cell_valid(w, a.tag)) {
        if (a.status) nt_store_u32(a.status, 1u);
        if (i0 < a.n) gp<float>(a.values)[i0] = 0.0f;
        if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = 0.0f;
        if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = 0.0f;
        return;
    }
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        u = nt_load(a.rx[p0] + uint64_t(cell) * 16u);
        w = nt_load(a.rx[p1] + uint64_t(cell) * 16u);
        if (cell_valid(u, a.tag) && cell_valid(w, a.tag)) break;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) {
            if (a.status) nt_store_u32(a.status, 1u);
            if (i0 < a.n) gp<float>(a.values)[i0] = 0.0f;
            if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = 0.0f;
            if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = 0.0f;
            return;
        }
    }
#endif
    const auto add3 = [&](float own, uint32_t ub, uint32_t wb) -> float {
        if (me == 0u) return (own + bitsf(ub)) + bitsf(wb);
        if (me == 1u) return (bitsf(ub) + own) + bitsf(wb);
        return (bitsf(ub) + bitsf(wb)) + own;
    };
    const float s0 = add3(own0, u[0], w[0]), s1 = add3(own1, u[1], w[1]), s2 = add3(own2, u[2], w[2]);
    float sc = 1.0f;
    if (a.scale) sc = gp<const float>(a.scale)[0];
    if (i0 < a.n) gp<float>(a.values)[i0] = s0 * sc;
    if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = s1 * sc;
    if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = s2 * sc;
}

extern "C" __global__ __launch_bounds__(64) void vj_hy41_draft_pick_cell(DraftPickKA a) {
    if (threadIdx.x != 0u) return;
    if (failed(a.status)) { gp<uint32_t>(a.picked)[a.slot] = 0u; return; }
    Best best{-INFINITY, kVocab};
    for (uint32_t i = 0; i < a.count; ++i) {
        const Best v = gp<const Best>(a.parts)[i];
        if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
    }
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const U4 own = make_cell(fbits(best.value), best.id, 0u, a.tag);
    if (a.tx[p0]) nt_store(a.tx[p0], own);
    if (a.tx[p1]) nt_store(a.tx[p1], own);
    U4 u, w;
#ifdef HY41_EMU
    u = nt_load(a.rx[p0]);
    w = nt_load(a.rx[p1]);
    if (!cell_valid(u, a.tag) || !cell_valid(w, a.tag)) {
        if (a.status) nt_store_u32(a.status, 1u);
        gp<uint32_t>(a.picked)[a.slot] = 0u;
        return;
    }
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        u = nt_load(a.rx[p0]);
        w = nt_load(a.rx[p1]);
        if (cell_valid(u, a.tag) && cell_valid(w, a.tag)) break;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) {
            if (a.status) nt_store_u32(a.status, 1u);
            gp<uint32_t>(a.picked)[a.slot] = 0u;
            return;
        }
    }
#endif
    for (uint32_t p = 0; p < 2u; ++p) {
        const U4& c = p ? w : u;
        const Best v{bitsf(c[0]), c[1]};
        if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
    }
    gp<uint32_t>(a.picked)[a.slot] = best.id;
}
