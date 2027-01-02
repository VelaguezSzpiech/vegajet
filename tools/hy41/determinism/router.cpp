// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only counterexample. Synthetic logits use a single attended column
// for two padded rows. No inference weights or claim about checkpoint data.
#include <bit>
#include <cassert>
#include <vector>
#include <hip/hip_runtime.h>
#define __hip_atomic_fetch_or(p, v, o, s) (*(p) |= (v))
#define VJ_EXPERT_LIB
#include "ops/kernels/vj_hy41_prefill_expert.hip"
#undef VJ_FI
#undef VJ_WG
#include "ops/kernels/vj_hy41_prefill_rows128.hip"
#undef VJ_FI
#undef VJ_WG
#define vj_mac32 vj_mac32_a
#define VjF16 VjF16a
#define VjScalarPtr VjScalarPtrA
#include "ops/kernels/vj_hy41_prefill_attn.hip"
#define VJ_SMALL_LIB
#include "ops/kernels/vj_hy41_prefill_small.hip"

template<int T>
static uint32_t dot() {
    // All IQ4_XS codes 8 map to 1. Each 32-value group has scale 1.
    alignas(64) float x[128 * T]{};
    x[0] = 1.f;
    x[4 * T] = 0.1f;
    x[16 * T] = -1.f;
    uint32_t q[16];
    for (auto& v : q) v = 0x88888888u;
    float acc[T]{};
    vj_iq4_half_v7<T>(0xaaaa3c00u, 0x1111u, q, uint64_t(x), acc);
    return std::bit_cast<uint32_t>(acc[0]);
}

extern "C" uint32_t expert_bits(uint32_t row, float pad1, float pad2, uint32_t* width) {
    constexpr uint32_t expert = 16;
    VjHy41MoeArgs args{};
    args.N = row < 64 ? 64 : 128;
    assert(row + 2 < args.N);
    std::vector<float> logits(args.N * kPreE, -3.f);
    float bias[kPreE]{};
    uint32_t ids[128 * kPreK]{}, bitmap[kPreE * 4]{}, map[128 * kPreK]{}, tokens[8]{};
    args.logits = uint64_t(logits.data());
    args.bias = uint64_t(bias); args.ids = uint64_t(ids);
    args.bitmap = uint64_t(bitmap); args.map = uint64_t(map);
    for (int c = 0; c < 4; ++c) {
        args.token[c] = uint64_t(tokens);
        args.cap[c] = 1;
    }
    for (uint32_t t = 0; t < args.N; ++t) {
        for (int e = 0; e < 15; ++e) logits[t*kPreE + e] = 3.f;
        logits[t*kPreE+15] = 0.00025f;
        logits[t*kPreE+expert] = t == row ? 1.f : t == row + 1 ? pad1 : t == row + 2 ? pad2 : 0.f;
        float keys[kPreE], top[kPreK];
        VjRoute route[64];
        for (int j = 0; j < 64; ++j) vj_route_keys(args, t, j, keys, route[j]);
        for (int j = 0; j < 64; ++j) vj_route_rank(args, t, j, keys, route[j], top);
    }
    const auto i = row * kPreK + 15;
    assert(ids[i] == expert);
    uint32_t n = 0, counts[4] = {};
    // The global task offset has no effect on a tile's arithmetic. Rebase
    // this expert to task zero, retaining all token rank and bitmap data.
    if (args.N == 128) {
        VjR128Plan p{};
        vj_r128_read<true>(args, expert, p, n, counts);
        vj_r128_choice<true>(args, p, i);
    } else {
        VjSmPlan p{};
        vj_sm_plan_read(args, expert, p, n, counts);
        vj_sm_plan_choice(args, p, i);
    }
    assert(tokens[0] == row && (map[i] >> 28) < 4);
    *width = 8u >> (map[i] >> 28);
    assert(*width == 1 || *width == 4);
    return *width == 1 ? dot<1>() : dot<4>();
}
