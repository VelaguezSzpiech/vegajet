// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_router_r3k6.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace vj_kfd_gap {
constexpr unsigned layers = 40, dim = vjds41super::kDim, experts = vjds41super::kRows, top = vjds41super::kTopK;
constexpr unsigned q = 1280, kv = 512, heads = 64, ctx = 20;
constexpr unsigned win_stride = 528, cmp_stride = 288;
constexpr size_t mib = 1u << 20, spread_stride = 64 * mib;
constexpr size_t real_launches = layers * 5, stamp_count = real_launches + 1;
static_assert(top == vj_r3k6::kTopK);

// Same shapes as the earlier synthetic HIP baselines, not a reconstruction
// of the live token's tensor aliases, rank shards, or compressed-row selection.
struct Inputs {
    uint16_t rw[experts * dim];
    float rx[dim], bias[experts];
    uint8_t w[(q + kv) * dim / 2];
    uint16_t ws[(q + kv) * dim / 32];
    uint8_t x[dim];
    float xs[dim / 32], gamma[q + kv];
    float query[heads * kv], sink[heads], rope[32];
    int32_t sel[128];
    uint8_t win[128][win_stride], cmp[128][cmp_stride];
};
struct alignas(16) Outputs {
    float yq[q], ykv[kv], nq[q], nkv[kv];
    uint8_t qq[q];
    float scale[q / 32];
    uint16_t csa[heads * kv];
    float logits[experts];
    int32_t ids[top];
    float weights[top];
    int32_t k_eff;
    uint32_t router_status, csa_status, reserved;
};
static_assert(offsetof(Outputs, reserved) + 4 == sizeof(Outputs));
static_assert(sizeof(Inputs) % 4 == 0 && sizeof(Outputs) % 16 == 0);
constexpr size_t compact_stride = (sizeof(Inputs) + 255) & ~size_t{255};
constexpr size_t spread_bytes = (layers - 1) * spread_stride + compact_stride;
static_assert(spread_bytes > 2 * 1024 * mib);
using OutputImage = std::array<Outputs, layers>;

inline void fill_input(Inputs& a, unsigned layer) {
    uint32_t seed = 41u + layer;
    const auto rng = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    const auto sample = [&] { return float(int32_t(rng() % 65536) - 32768) / 131072; };
    for (auto& i : a.rw) {
        const float f = sample();
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof f);
        i = uint16_t(bits >> 16);
    }
    for (auto& f : a.rx) f = sample();
    for (auto& f : a.bias) f = sample();
    for (auto& b : a.w) b = uint8_t(rng());
    for (auto& s : a.ws) s = uint16_t(0x2000u + rng() % 256u);
    for (auto& b : a.x) b = uint8_t(rng());
    for (auto& f : a.xs) f = 0.003f;
    for (auto& f : a.gamma) f = 0.875f;
    for (auto& f : a.query) f = sample();
    for (auto& f : a.sink) f = -0.5f;
    for (unsigned i = 0; i < 32; ++i) a.rope[i] = 0.01f / (i + 1);
    for (unsigned r = 0; r < 128; ++r) {
        a.sel[r] = r % 7 ? int32_t(r) : -1;
        for (unsigned j = 0; j < kv; ++j) a.win[r][j] = uint8_t(8 + rng() % 80 + (rng() & 128));
        for (unsigned j = kv; j < win_stride; ++j) a.win[r][j] = uint8_t(116 + rng() % 3);
        for (unsigned j = 0; j < 256; ++j) a.cmp[r][j] = uint8_t(rng());
        for (unsigned j = 256; j < cmp_stride; ++j) a.cmp[r][j] = uint8_t(1 + rng() % 6);
    }
}

inline void poison_output(OutputImage& img, uint8_t poison) {
    std::memset(img.data(), poison, sizeof img);
    for (auto& l : img) l.router_status = l.csa_status = l.reserved = 0;
}
inline bool output_status_ok(const OutputImage& img) {
    for (const auto& l : img) if (l.router_status || l.csa_status || l.k_eff != int32_t(top)) return false;
    return true;
}
inline bool exact(const OutputImage& a, const OutputImage& b) {
    return std::memcmp(a.data(), b.data(), sizeof a) == 0;
}

struct Top6Args {
    uint64_t logits, bias, ids, weights, k_eff;
    int32_t tokens, experts, top_k, stride;
    float temp, scale, top_p;
    int32_t min_k, renorm;
};
struct StampArgs { uint64_t va; uint32_t idx, pad; };
static_assert(offsetof(Top6Args, renorm) == 72 && offsetof(StampArgs, idx) == 8);
// ELF explicit byte counts; never pass trailing C++ struct padding as arguments.
constexpr size_t top6_bytes = 76, stamp_bytes = 12;
enum Op { Logits, Top6, Dual, Rms, Csa, Stamp, Scrub, Count };
struct Kernel { const char* object; const char* symbol; unsigned wg; };
inline constexpr std::array<Kernel, Count> kernels{{
    {"vj_ds41_router_gemv.hsaco", "vj_ds41_router_logits", 256},
    {"vj_router_r3k6.hsaco", vj_r3k6::kSymbol, vj_r3k6::kThreads},
    {"vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_dual_ultra", 128},
    {"vj_ds41_rms_quant_fast.hsaco", "vj_ds41_rms_quant_pair_fast", 512},
    {"vj_ds41_csa_attn_ultra.hsaco", "vj_ds41_csa_attn_ultra", 256},
    {"vj_kfd_base.hsaco", "vj_kfd_stamp_realtime", 1},
    {"vj_kfd_base.hsaco", "kfd_memcpy_u32", 256},
}};
struct Launch {
    Op op;
    unsigned groups;
    size_t bytes;
    alignas(16) std::array<uint8_t, 128> args{};
};
template <class A> inline Launch pack(Op op, unsigned groups, const A& args, size_t bytes = sizeof(A)) {
    static_assert(std::is_trivially_copyable_v<A> && sizeof(A) <= 128);
    Launch l{op, groups, bytes, {}};
    std::memcpy(l.args.data(), &args, bytes);
    return l;
}
inline std::vector<Launch> make_batch(uint64_t inputs, size_t stride, uint64_t outputs, uint64_t stamps = 0) {
    using namespace vjds41spec;
    std::vector<Launch> batch;
    batch.reserve(real_launches + (stamps ? stamp_count : 0));
    uint32_t stamp = 0;
    const auto append_stamp = [&] {
        if (stamps) batch.push_back(pack(Stamp, 1, StampArgs{stamps, stamp++, 0}, stamp_bytes));
    };
    const auto append = [&](const Launch& l) { batch.push_back(l); append_stamp(); };
    append_stamp();
    for (unsigned l = 0; l < layers; ++l) {
        const auto i = inputs + l * stride, o = outputs + l * sizeof(Outputs);
        const RouterLogitsArgs logits{i + offsetof(Inputs, rx), i + offsetof(Inputs, rw),
            o + offsetof(Outputs, logits), o + offsetof(Outputs, router_status), dim, experts, 1, 0};
        const Top6Args top6{logits.y, i + offsetof(Inputs, bias), o + offsetof(Outputs, ids),
            o + offsetof(Outputs, weights), o + offsetof(Outputs, k_eff), 1, experts, top, top,
            1.f, 1.5f, 0.f, 1, 0};
        append(pack(Logits, 240, logits));
        append(pack(Top6, 1, top6, top6_bytes));
        const uint64_t w = i + offsetof(Inputs, w), ws = i + offsetof(Inputs, ws);
        // kTrunkW4A8 = 2, four output rows per group per side.
        const vjds41trunk_b::TrunkGemvDualArgs dual{w, ws, w + q * dim / 2, ws + q * dim / 16,
            i + offsetof(Inputs, x), i + offsetof(Inputs, xs), o + offsetof(Outputs, yq), o + offsetof(Outputs, ykv),
            q, kv, dim, q / 4, kv / 4, 2, 0};
        append(pack(Dual, dual.grid_a + dual.grid_b, dual));
        const uint64_t gamma = i + offsetof(Inputs, gamma);
        RmsQuantPairArgs pair{};
        pair.q = {dual.y_a, gamma, o + offsetof(Outputs, nq), o + offsetof(Outputs, qq),
                  o + offsetof(Outputs, scale), q, 1, 1e-20f, 0, 0};
        pair.kv = {dual.y_b, gamma + q * sizeof(float), o + offsetof(Outputs, nkv), 0, 0, kv, 2, 1e-20f, 0, 0};
        append(pack(Rms, 2, pair));
        MlaLatentArgs a{};
        a.qh = i + offsetof(Inputs, query); a.win = i + offsetof(Inputs, win); a.cmp = i + offsetof(Inputs, cmp);
        a.sel = i + offsetof(Inputs, sel); a.sink = i + offsetof(Inputs, sink); a.rope = i + offsetof(Inputs, rope);
        a.oq = o + offsetof(Outputs, csa); a.status = o + offsetof(Outputs, csa_status);
        a.pos = ctx - 1; a.heads = heads; a.lat = kv; a.rope_dim = 64;
        a.win_slots = a.window = a.n_sel = 128; a.win_stride = win_stride; a.cmp_stride = cmp_stride;
        a.flags = kMlaFlagBf16Out; a.pad = 4; a.softmax_scale = 0.04419417382415922f;
        append(pack(Csa, heads, a));
    }
    return batch;
}

// Eviction stress, not a guarantee of cold TLBs. Read and write separate
// 32 MiB regions, then bracket the real work with just two MRI stamps.
constexpr size_t scrub_bytes = 32 * mib;
struct ScrubArgs { uint64_t dst, src, words; };
inline void prepend_scrub_and_bracket(std::vector<Launch>& batch, uint64_t scrub, uint64_t stamps) {
    constexpr unsigned wg = kernels[Scrub].wg;
    static_assert(scrub_bytes % (4 * wg) == 0);
    batch.insert(batch.begin(), {
        pack(Scrub, scrub_bytes / (4 * wg), ScrubArgs{scrub + scrub_bytes, scrub, scrub_bytes / 4}),
        pack(Stamp, 1, StampArgs{stamps, 0, 0}, stamp_bytes),
    });
    batch.push_back(pack(Stamp, 1, StampArgs{stamps, 1, 0}, stamp_bytes));
}
} // namespace vj_kfd_gap
