// SPDX-License-Identifier: AGPL-3.0-only
// Rung 2a: Raw M=1 dynamic-k routed-expert pruning (VJ_DS41_RAW_DYNK_MIN / _THRESH).
//
// BOUNDED-QUALITY. Opt-in only; never part of the lossless scoreboard.
//
// After the router's Top-6 (weights already normalised, rank-ordered by the
// router), keep the smallest k_eff >= kmin experts whose cumulative weight
// reaches thresh * total. Every consumer (GU, SwiGLU bridge, down) evaluates the
// same pure function on the same immutable router outputs, so no device writes
// to the router buffers are needed and no cross-workgroup race exists:
//   - GU / bridge workgroups of a dropped slot return before touching HBM;
//   - the down workgroup of a dropped slot writes an exact +0 row block (the
//     combine then adds +0 * w == +0, identical to an id=-1 / w=0 slot);
//   - kept slots' down rows are multiplied by the renormalisation factor
//     total / kept (exactly 1.0f when nothing is dropped).
// Identity (bit-exact stock route) whenever kmin >= 6, !(thresh < 1), the row
// is non-standard (invalid / duplicate ids, non-finite or non-positive
// weights), or nothing falls below the threshold.
#pragma once
#include <stdint.h>
#include <stddef.h>

namespace fitq_dynk {
using U = uint32_t;
constexpr U slots = 6, all = (1u << slots) - 1u;
constexpr U abi_v1 = 0x444b3031u; // "DK01"

struct alignas(8) Policy {
    U kmin;      // 1..6 (6 = identity)
    float thresh;// 0..1 (>= 1 or NaN = identity)
    U renorm;    // 1: rescale kept experts to the original total mass
    U abi;       // abi_v1
};
static_assert(sizeof(Policy) == 16);

struct Decision {
    U keep;      // bit j set: slot j is kept
    float scale; // multiply kept down rows by this (1.0f when keep == all)
    U k_eff;
};

#if defined(__HIPCC__) || defined(__HIP__)
#define DK_HD __host__ __device__ __forceinline__
#else
#define DK_HD inline
#endif
#if defined(__clang__)
#define DK_UNROLL _Pragma("unroll")
#else
#define DK_UNROLL
#endif

DK_HD bool finite_positive(float w) {
    // Rejects NaN, +-inf, -0, 0 and negatives without <cmath>.
    return w > 0.f && w <= 3.4028234663852886e38f;
}

DK_HD bool policy_valid(Policy p) {
    return p.abi == abi_v1 && p.kmin >= 1u && p.kmin <= slots && p.renorm <= 1u;
}

DK_HD bool policy_identity(Policy p) {
    return !policy_valid(p) || p.kmin >= slots || !(p.thresh < 1.f);
}

// ids are signed router outputs; experts is the bank's slab count.
template<class I, class W>
DK_HD Decision decide(I ids, W w, U experts, Policy p) {
    Decision d{all, 1.f, slots};
    if (policy_identity(p)) return d;
    float v[slots];
    int e[slots];
DK_UNROLL
    for (U i = 0; i < slots; ++i) {
        v[i] = w[i];
        e[i] = ids[i];
    }
DK_UNROLL
    for (U i = 0; i < slots; ++i) {
        if (e[i] < 0 || U(e[i]) >= experts || !finite_positive(v[i])) return d;
        for (U j = 0; j < i; ++j)
            if (e[i] == e[j]) return d;
    }
    // Rank by weight descending, ties by slot (the router's own order). All
    // sums run in slot order with constant indices (no private arrays). The
    // router already emits rank order, so slot order == rank order in practice;
    // float addition is monotone, so "mass before j" is monotone in rank and the
    // kept set is always a rank prefix.
    float total = 0.f;
DK_UNROLL
    for (U i = 0; i < slots; ++i) total += v[i];
    const float target = p.thresh * total;
    float kept = 0.f;
    U keep = 0, k = 0;
DK_UNROLL
    for (U j = 0; j < slots; ++j) {
        U rank = 0;
        float before = 0.f;
DK_UNROLL
        for (U i = 0; i < slots; ++i) {
            const bool higher = v[i] > v[j] || (v[i] == v[j] && i < j);
            rank += higher ? 1u : 0u;
            before += higher ? v[i] : 0.f;
        }
        // Slot of rank r survives iff fewer than kmin rank above it or the mass
        // of all higher-ranked experts is still below the target.
        if (rank < p.kmin || before < target) {
            keep |= 1u << j;
            kept += v[j];
            ++k;
        }
    }
    d.keep = keep;
    d.k_eff = k;
    d.scale = (keep == all || !p.renorm) ? 1.f : total / kept;
    return d;
}

DK_HD bool kept(const Decision& d, U slot) { return slot < slots && ((d.keep >> slot) & 1u); }

// Host reference of the combine contribution for one output row (stock order:
// slot 0 + ... + 5, then the shared expert; we only model the routed part).
// rows[j] is down_j(x) for slot j (only read for kept slots).
template<class R>
DK_HD float routed_combine(const Decision& d, const float* w, R rows) {
    float s = 0.f;
    for (U j = 0; j < slots; ++j) {
        const float y = kept(d, j) ? rows(j) * d.scale : 0.f;
        s += y * w[j];
    }
    return s;
}
#undef DK_HD
#undef DK_UNROLL
} // namespace fitq_dynk
