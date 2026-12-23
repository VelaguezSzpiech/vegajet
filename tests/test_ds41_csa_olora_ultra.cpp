// SPDX-License-Identifier: AGPL-3.0-only
// Execute both ultra bodies on the CPU: real W4 stage/dot/reduce and CSA grid, softmax,
// merge, RoPE and stores. The CSA shader's ISA-specific decode/exp/shuffle leaves are emulated.
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#define VJ_MLA_PART 4
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"

#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include "core/ds41_shard_attn_tp3.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
using csa_gci32 = const int32_t;
float csa_e4m3_scaled8(uint32_t c) { return vj_csa::e4m3_dec(uint8_t(c)) * (1.0f / 256.0f); }
float csa_exp_le0(float f) { return f < -87.0f ? 0.0f : std::exp(f); }
void csa_load_row8(csa_gcu8* row, bool win, uint32_t lane, const float* e4, const float* e2, float* kv) {
    const float s = win ? vj_csa::e8m0_dec(row[512u + lane / 4u])
                        : vj_csa::e4m3_dec(row[256u + lane / 2u]);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t d = lane * 8u + k;
        kv[k] = (win ? e4[row[d]] * 256.0f : e2[(row[d / 2u] >> (4u * (d & 1u))) & 15u]) * s;
    }
}
}
namespace vjmla {
// CSA waves can take different row counts and skip independently; use wave-local, not WG-wide, shuffles.
float wave_sum64(float v) {
    static VjEmuBarrier b0(64), b1(64), b2(64), b3(64);
    VjEmuBarrier* const bar[] = {&b0, &b1, &b2, &b3};
    auto& b = *bar[threadIdx.x / 64u];
    for (uint32_t shift : {16u, 8u, 4u, 2u, 1u, 32u}) {
        vj_emu_shfl[threadIdx.x] = v;
        b.wait();
        const float add = vj_emu_shfl[threadIdx.x ^ shift];
        b.wait();
        v += add;
    }
    return v;
}
}
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "ops/kernels/vj_ds41_csa_attn_ultra.hiph"
#ifdef VJ_TEST_CSA_FAST
#define VJ_DS41_CSA_FAST_BUILD 1
#include "ops/kernels/vj_ds41_csa_attn_ultra.hiph"
#undef VJ_DS41_CSA_FAST_BUILD
#endif

namespace {
using namespace vegajet;
using vjds41spec::MlaLatentArgs;
constexpr uint32_t heads = 64, dim = 512, groups = 8, dg = heads * dim / groups;
constexpr uint16_t poison = 0x3fa0;

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } } while (0)

bool same(const vmling::Dispatch& a, const vmling::Dispatch& b) {
    return a.symbol == b.symbol && a.object == b.object && a.args == b.args && a.wg_x == b.wg_x &&
           a.grid_x == b.grid_x && a.grid_y == b.grid_y && a.grid_z == b.grid_z && a.kernarg_bytes == b.kernarg_bytes;
}
MlaLatentArgs args_of(const vmling::Dispatch& d) {
    MlaLatentArgs a{};
    REQUIRE(d.args.size() == sizeof a);
    std::memcpy(&a, d.args.data(), sizeof a);
    return a;
}

std::vector<uint8_t> weights(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    std::vector<float> f(size_t(rows) * cols);
    for (float& x : f) x = dist(rng);
    const auto p = quant::pack_f32_to_vj_q4_dot8(f.data(), rows, cols, false);
    std::vector<uint8_t> image(p.qs.size() * 4 + p.ds.size() * 2);
    std::memcpy(image.data(), p.qs.data(), p.qs.size() * 4);
    std::memcpy(image.data() + p.qs.size() * 4, p.ds.data(), p.ds.size() * 2);
    return image;
}

float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float max_err = 0.0f;
    for (size_t j = 0; j < a.size(); ++j) {
        REQUIRE(std::isfinite(a[j]) && std::isfinite(b[j]));
        max_err = std::max(max_err, std::fabs(a[j] - b[j]));
    }
    return max_err;
}

void ultra_woa(const vmds41::WoAIn& w, const vmling::Dispatch& d) {
    vj_emu_launch(dim3(d.grid_x / d.wg_x, d.grid_y, d.grid_z), dim3(d.wg_x), true, [&] {
        vjdelta::vj_mla_olora_w4_ultra(reinterpret_cast<const uint16_t*>(w.o), reinterpret_cast<const uint8_t*>(w.wo_a),
                                     reinterpret_cast<void*>(w.out), w.m, w.R, w.dg, w.o_stride, w.out_stride, w.flags);
    });
}

void rank_case(uint32_t rank) {
    const auto hs = shard_attn_tp3::head_slice(heads, 3, rank);
    const auto gs = shard_attn_tp3::groups_touched(groups, heads, hs);
    const uint32_t g0 = gs.begin * (heads / groups), g1 = gs.end * (heads / groups);
    REQUIRE(g1 - g0 > hs.size());
    std::mt19937 rng(rank + 413u);
    std::uniform_real_distribution<float> qdist(-0.5f, 0.5f);
    std::vector<float4> q(size_t(hs.size()) * dim / 4u);
    for (auto& f : q) f = {qdist(rng), qdist(rng), qdist(rng), qdist(rng)};
    std::vector<uint8_t> win(128u * 528u), cmp(5u * 288u);
    for (uint32_t r = 0; r < 128u; ++r) {
        for (uint32_t d = 0; d < dim; ++d) {
            // Vary sign and mantissa; avoid reserved NaN codes.
            win[r * 528u + d] = uint8_t(8u + rng() % 80u + (rng() & 128u));
        }
        for (uint32_t k = 0; k < 16u; ++k) win[r * 528u + 512u + k] = uint8_t(116u + rng() % 3u);
    }
    for (uint32_t r = 0; r < 5u; ++r) {
        for (uint32_t d = 0; d < 256u; ++d) cmp[r * 288u + d] = uint8_t(rng());
        for (uint32_t k = 0; k < 32u; ++k) cmp[r * 288u + 256u + k] = uint8_t(1u + rng() % 6u);
    }
    std::array<int32_t, 5> sel{0, -1, 2, 7, 4};  // include masked and out-of-visible selections
    std::array<float, heads> sink{};
    std::array<float, 32> rope{};
    for (auto& f : sink) f = qdist(rng);
    for (size_t j = 0; j < rope.size(); ++j) rope[j] = std::pow(10000.0f, -float(j) / 32.0f);
    std::vector<uint16_t> ref(heads * dim, poison), got(ref);
    std::vector<uint32_t> got_words(got.size() / 2u, uint32_t(poison) | (uint32_t(poison) << 16));
    uint32_t status = 0;
    vmds41::CsaAttnIn in{};
    in.qh = uint64_t(q.data()); in.win = uint64_t(win.data()); in.cmp = uint64_t(cmp.data());
    in.sel = uint64_t(sel.data()); in.sink = uint64_t(sink.data()); in.rope = uint64_t(rope.data());
    in.oq = uint64_t(ref.data()); in.status = uint64_t(&status);
    in.qh_bytes = q.size() * sizeof(float4); in.oq_bytes = ref.size() * 2;
    in.pos = 20; in.n_sel = sel.size(); in.ratio = 4; in.wph = 4; in.ws = 0x12000;
    in.head0 = hs.begin; in.local_heads = hs.size(); in.ultra_groups = groups;
    constexpr uint32_t R = 5u;
    const auto w4 = weights(gs.size() * R, dg, rank + 71u);
    std::vector<float> y(gs.size() * R + 7u, -99.0f), z(y), corrupt(y);
    vmds41::WoAIn w{};
    w.o = in.oq + uint64_t(g0) * dim * 2; w.o_bytes = in.oq_bytes - uint64_t(g0) * dim * 2;
    w.wo_a = uint64_t(w4.data()); w.wo_a_bytes = w4.size();
    w.out = uint64_t(y.data()); w.out_bytes = y.size() * sizeof(float);
    w.R = R; w.groups = gs.size(); w.dg = dg; w.o_stride = heads * dim;
    w.out_stride = y.size(); w.flags = vmds41::kFlagOutF32; w.w4 = true;

    vmling::Dispatch base_csa, base_woa, csa, woa;
    uint32_t off = 0;
    unsetenv("VJ_DS41_CSA_OLORA_ULTRA");
    REQUIRE(vmds41::pack_csa_attn(in, &base_csa, &off, nullptr));
    REQUIRE(vmds41::pack_wo_a(w, &base_woa, nullptr));
    REQUIRE(!vmds41::csa_olora_object_enabled(vmds41::kCsaUltraObject));
    REQUIRE(!vmds41::csa_olora_object_enabled(vmds41::kWoAW4UltraObject));
    REQUIRE(vmds41::csa_olora_object_enabled(vmds41::kCsaAttnObject));
    REQUIRE(vmds41::csa_olora_object_enabled(vmds41::kWoAW4Object));
    REQUIRE(base_csa.symbol == "vj_ds41_csa_attn" && base_csa.object == "vj_ds41_csa_attn.hsaco");
    REQUIRE(base_csa.grid_x == hs.size() * 4u * 256u && off == 72u);
    REQUIRE(base_woa.symbol == "_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj" && base_woa.object == "vj_mla_olora_w4.hsaco");
    const MlaLatentArgs a = args_of(base_csa);
    const MlaLatentArgs expected{in.qh, in.win, in.cmp, in.sel, in.sink, in.rope, in.oq, in.ws, in.status,
        in.pos, heads, dim, 64, 128, in.n_sel, 528, 288, 0, 0, 0.04419417382415922f,
        1u | (hs.begin << 8) | (hs.size() << 16), 128, in.ratio};
    REQUIRE(std::memcmp(&a, &expected, sizeof a) == 0);
    const uint64_t want64[] = {w.o, w.wo_a, w.out};
    const uint32_t want32[] = {w.m, w.R, w.dg, w.o_stride, w.out_stride, w.flags};
    REQUIRE(base_woa.args.size() == sizeof want64 + sizeof want32);
    REQUIRE(std::memcmp(base_woa.args.data(), want64, sizeof want64) == 0);
    REQUIRE(std::memcmp(base_woa.args.data() + sizeof want64, want32, sizeof want32) == 0);
    for (const char* disabled : {"0", "true", "11"}) {
        setenv("VJ_DS41_CSA_OLORA_ULTRA", disabled, 1);
        REQUIRE(!vmds41::csa_olora_object_enabled(vmds41::kCsaUltraObject));
        REQUIRE(vmds41::pack_csa_attn(in, &csa, &off, nullptr) && same(base_csa, csa));
        REQUIRE(vmds41::pack_wo_a(w, &woa, nullptr) && same(base_woa, woa));
    }
    REQUIRE(vj_ds41_cpu_csa_attn(a) == 0 && status == 0);
    REQUIRE(!vj_olora_wo_a_w4_launch(reinterpret_cast<const void*>(w.o), w4.data(), y.data(), w.m, w.groups,
                                     w.R, w.dg, w.o_stride, w.out_stride, w.flags, nullptr));

    setenv("VJ_DS41_CSA_OLORA_ULTRA", "1", 1);
    REQUIRE(vmds41::csa_olora_object_enabled(vmds41::kCsaUltraObject));
    REQUIRE(vmds41::csa_olora_object_enabled(vmds41::kWoAW4UltraObject));
    const vmengine::RankState::Ds41GridPatch patch{0, 0, hs.size() * 256u, base_csa.grid_x,
                                                    vmds41::kCsaGridPosCut, 0x1000, 0x2000};
    // Include a rewind across the cut, as in replay/speculative verification.
    for (uint32_t p : {0u, 20u, 127u, 128u, 512u, 20u}) {
        auto tmp = in; tmp.pos = p;
        REQUIRE(vmds41::pack_csa_attn(tmp, &csa, &off, nullptr));
        const bool early = p < 128u;
        REQUIRE(csa.symbol == (early ? vmds41::kCsaUltraSymbol : vmds41::kCsaAttnSymbol));
        REQUIRE(csa.grid_x == vmds41::csa_attn_grid_x(in.wph, p, hs.size()) && off == 72u);
        REQUIRE(patch.grid_at(p) == csa.grid_x && patch.kernel_at(p) == (early ? 0x1000u : 0x2000u));
        if (!early) REQUIRE(args_of(csa).flags == a.flags);
    }
    auto not_sliced = in; not_sliced.ultra_groups = 0;
    REQUIRE(vmds41::pack_csa_attn(not_sliced, &csa, &off, nullptr) && same(base_csa, csa));
    in.oq = uint64_t(got_words.data());
    REQUIRE(vmds41::pack_csa_attn(in, &csa, &off, nullptr) && csa.symbol == vmds41::kCsaUltraSymbol);
    const auto ultra_args = args_of(csa);
    vj_emu_launch(dim3(csa.grid_x / csa.wg_x), dim3(csa.wg_x), true, [&] { vj_ds41_csa_attn_ultra(ultra_args); });
    REQUIRE(status == 0);
    std::memcpy(got.data(), got_words.data(), got.size() * 2u);
#ifdef VJ_TEST_CSA_FAST
    if (!rank) {
        std::vector<uint32_t> fast(got_words.size(), uint32_t(poison) | (uint32_t(poison) << 16));
        setenv("VJ_DS41_CSA_FAST", "1", 1);
        auto opt = in;
        opt.oq = uint64_t(fast.data());
        REQUIRE(vmds41::pack_csa_attn(opt, &csa, &off, nullptr) && csa.symbol == vmds41::kCsaFastSymbol);
        auto fa = args_of(csa);
        vj_emu_launch(dim3(csa.grid_x / csa.wg_x), dim3(csa.wg_x), true, [&] { vj_ds41_csa_fast(fa); });
        REQUIRE(status == 0 && fast == got_words);
        opt.pos = 128;
        REQUIRE(vmds41::pack_csa_attn(opt, &csa, &off, nullptr) && csa.symbol == vmds41::kCsaAttnSymbol);
        opt.wph = 1;
        REQUIRE(vmds41::pack_csa_attn(opt, &csa, &off, nullptr) && csa.symbol == vmds41::kCsaFastSymbol);
        opt.pos = 513;
        REQUIRE(vmds41::pack_csa_attn(opt, &csa, &off, nullptr) && csa.symbol == vmds41::kCsaAttnSymbol);
        // Independent wrap oracle: rotate the physical window into logical order
        // and replay the old full-window kernel with zero RoPE frequencies.
        std::array<float, 32> zero_rope{};
        fa.flags = vjds41spec::kMlaFlagBf16Out | (1u << vjds41spec::kMlaHeadsShift);
        fa.pad = 0; fa.cmp_visible = 5; fa.rope = uint64_t(zero_rope.data());
        std::vector<uint8_t> rotated(win.size());
        std::vector<uint32_t> oracle(fast.size());
        for (const uint32_t pos : {128u, 511u}) {
            fa.pos = pos;
            for (uint32_t t = 0; t < 128; ++t)
                std::memcpy(rotated.data() + t * 528u, win.data() + ((pos + 1u + t) & 127u) * 528u, 528u);
            auto old = fa; old.pos = 127; old.win = uint64_t(rotated.data()); old.oq = uint64_t(oracle.data());
            vj_emu_launch(dim3(1), dim3(256), true, [&] { vj_ds41_csa_attn_ultra(old); });
            vj_emu_launch(dim3(1), dim3(256), true, [&] { vj_ds41_csa_fast(fa); });
            REQUIRE(status == 0 && std::equal(oracle.begin(), oracle.begin() + 256, fast.begin()));
            if (pos == 128) {
                std::fill_n(rotated.data(), 512, uint8_t(100));
                vj_emu_launch(dim3(1), dim3(256), true, [&] { vj_ds41_csa_attn_ultra(old); });
                REQUIRE(!std::equal(oracle.begin(), oracle.begin() + 256, fast.begin()));
            }
        }
        unsetenv("VJ_DS41_CSA_FAST");
    }
#endif

    float err = 0.0f;
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t d = 0; d < dim; ++d) {
            const uint32_t ix = h * dim + d;
            if (h >= hs.begin && h < hs.end) {
                const float f = vj_csa::bf16_to_f32(got[ix]), r = vj_csa::bf16_to_f32(ref[ix]);
                REQUIRE(std::isfinite(f) && std::isfinite(r));
                err = std::max(err, std::fabs(f - r));
            } else if (h >= g0 && h < g1) REQUIRE(got[ix] == 0u);
            else REQUIRE(got[ix] == poison);
        }
    }
    REQUIRE(err <= 1e-5f);
    w.o = uint64_t(got.data() + g0 * dim); w.out = uint64_t(z.data());
    REQUIRE(vmds41::pack_wo_a(w, &woa, nullptr));
    REQUIRE(woa.symbol == vmds41::kWoAW4UltraSymbol && woa.object == vmds41::kWoAW4UltraObject);
    REQUIRE(woa.grid_x == base_woa.grid_x && woa.grid_y == base_woa.grid_y && woa.grid_z == base_woa.grid_z);
    ultra_woa(w, woa);
    const float werr = max_abs(y, z);
    REQUIRE(werr <= 1e-5f);
    for (size_t i = gs.size() * R; i < z.size(); ++i) REQUIRE(z[i] == -99.0f);
    // Negative control: restore stale activation in ONE foreign head in a touched boundary group.
    const uint32_t bad_head = hs.begin > g0 ? g0 : hs.end;
    std::fill_n(got.data() + bad_head * dim, dim, poison);
    w.out = uint64_t(corrupt.data());
    ultra_woa(w, woa);
    const float negative = max_abs(corrupt, y);
    REQUIRE(negative > 1e-5f);
    std::printf("rank %u heads [%u,%u) groups [%u,%u) CSA max_abs_err %.9g W4 max_abs_err %.9g negative %.9g\n",
                rank, hs.begin, hs.end, gs.begin, gs.end, err, werr, negative);
}

void w4_tails() {
    // Two WGs in x, partial 32-column tile in the second K chunk, padded strides, BF16 output.
    constexpr uint32_t K = 4128, R = 19, stride = 24;
    std::vector<uint16_t> x(K + 32u);
    for (uint32_t i = 0; i < K; ++i) x[i] = vj_csa::f32_to_bf16(std::sin(float(i) * 0.17f));
    auto img = weights(R, K, 1237);
    std::array<uint16_t, stride> ref{}, got{};
    ref.fill(poison); got.fill(poison);
    vmds41::WoAIn w{};
    w.o = uint64_t(x.data()); w.wo_a = uint64_t(img.data()); w.out = uint64_t(got.data());
    w.o_bytes = x.size() * 2; w.wo_a_bytes = img.size(); w.out_bytes = sizeof got;
    w.groups = 1; w.R = R; w.dg = K; w.o_stride = x.size(); w.out_stride = stride; w.flags = 0u; w.w4 = true;
    vmling::Dispatch d;
    REQUIRE(vmds41::pack_wo_a(w, &d, nullptr) && d.symbol == vmds41::kWoAW4UltraSymbol);
    ultra_woa(w, d);
    REQUIRE(!vj_olora_wo_a_w4_launch(x.data(), img.data(), ref.data(), 1, 1, R, K, w.o_stride, stride, 0, nullptr));
    REQUIRE(ref == got);
    REQUIRE(std::all_of(got.begin() + R, got.end(), [](uint16_t h) { return h == poison; }));
}
}

#ifdef VJ_TEST_CSA_FAST
void ds41_qkv_rms_cpu_test();
#endif

int main() {
#ifdef VJ_TEST_CSA_FAST
    ds41_qkv_rms_cpu_test();
#endif
    for (uint32_t rank = 0; rank < 3u; ++rank) rank_case(rank);
    w4_tails();
    std::puts("CSA + oLoRA ultra CPU parity passed");
}
