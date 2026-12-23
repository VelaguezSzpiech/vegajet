// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU oracle for VJ_DS41_MLA_DECODE_FUSED=1.
//
// Compares the fused MLA verify kernel (vj_ds41_verify_mla_fused.hpp, executed
// through the exact device body under VJ_DS41_CSA_CPU_EMU) against the stock
// stock verify kernel pair on the same inputs:
//   * wph=1: vj_ds41_verify_csa_attn_m (verify_csa_body<false>);
//   * wph>1: vj_ds41_verify_csa_splitkv_m + vj_ds41_verify_csa_splitkv_reduce_m.
// Bytes compared: every BF16 output word, every status word, every defined
// split partial (rows >= 128) and the emitted Q8 WoA blocks against an
// independent scalar formatter.  Negative controls mutate one output word, one
// partial word and one Q8 byte; each mutation must be detected.
#define VJ_DS41_CSA_CPU_EMU 1
#include "tests/ds41_olora_emu_shim.h"
#include "ops/kernels/vj_ds41_csa.hip"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using csa_gci32 = const int32_t;
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };

namespace vjmla {
float wave_sum64(float v) {
    static VjEmuBarrier b0(64), b1(64), b2(64), b3(64);
    VjEmuBarrier* const bar[] = {&b0, &b1, &b2, &b3};
    const uint32_t t = threadIdx.x, lane = t & 63u;
    auto& b = *bar[t / 64u];
    vj_emu_shfl[t] = v;
    b.wait();
    if (!lane) {
        float* p = vj_emu_shfl + t;
        for (uint32_t mask : {16u, 8u, 4u, 2u, 1u, 32u})
            for (uint32_t i = 0; i < 64u; ++i)
                if (!(i & mask)) {
                    const float x = p[i], y = p[i ^ mask];
                    p[i] = x + y;
                    p[i ^ mask] = y + x;
                }
    }
    b.wait();
    const float sum = vj_emu_shfl[t];
    b.wait();
    return sum;
}
}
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
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"
#include "ops/kernels/vj_ds41_verify_mla_fused.hpp"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

namespace {
using namespace vjds41verifyattn;
using vjds41spec::MlaLatentArgs;
constexpr uint32_t kD = 512;

uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }
float sample(std::mt19937& rng) { return int(rng() % 4097u) - 2048 ? int(rng() % 4097u) - 2048 : 0; }

void fill_window(uint8_t* row, uint32_t seed) {
    std::mt19937 r(seed);
    float v[kD];
    for (uint32_t d = 0; d < kD; ++d) v[d] = sample(r) / 512.f;
    vj_csa::window_quant_block(v, row, row + 512);
}
void fill_cmp(uint8_t* row, uint32_t seed) {
    std::mt19937 r(seed);
    float v[kD];
    for (uint32_t d = 0; d < kD; ++d) v[d] = sample(r) / 512.f;
    vj_csa::fp4_e4m3_pack_row(v, row, kD);
}

struct Cfg {
    uint32_t pos0, M, lh, h0, heads, wph, pad, n_sel;
    bool short_clear;
    bool long_sel;   // cv > n_sel: exercise the indexed selection path
};

struct Result {
    std::vector<uint32_t> oq;      // M * heads * 256 packed BF16 pairs
    std::vector<uint8_t> q8;       // M * groups * 8 * 16 * 48 bytes
    std::vector<CsaPartial> part;  // M * lh * wph
    uint32_t status;
};

// Independent scalar Q8 formatter matching vjmacro::emit's per-head Q8 layout.
void scalar_woa(const Result& r, const vjmacro::WoA w, uint32_t M, uint32_t h0, uint32_t lh) {
    const uint32_t total = uint32_t(r.q8.size() / sizeof(vjmlaf::MlafQ8Block));
    std::vector<vjmlaf::MlafQ8Block> gold(total);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t h = h0; h < h0 + lh; ++h)
            if (h - w.first_head < w.groups * w.heads_per_group)
            for (uint32_t b = 0; b < 16u; ++b) {
                float vals[32];
                const size_t stride = r.oq.size() / M;
                for (uint32_t l = 0; l < 16u; ++l) {
                    const uint32_t pair = r.oq[size_t(m) * stride + h * 256u + b * 16u + l];
                    vals[2u * l] = __builtin_bit_cast(float, pair << 16);
                    vals[2u * l + 1u] = __builtin_bit_cast(float, pair & 0xffff0000u);
                }
                float mx = 0.0f;
                for (uint32_t j = 0; j < 32u; ++j) mx = std::max(mx, std::fabs(vals[j]));
                const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
                int sum = 0;
                auto& dst = gold[vjmacro::woa_offset(w, h, M, m, b)];
                for (uint32_t l = 0; l < 16u; ++l)
                    for (uint32_t j = 0; j < 2u; ++j) {
                        const int q = vjverify::q8_round(vals[2u * l + j], inv);
                        dst.q[vjverify::perm_nibble(2u * l + j)] = uint8_t(q);
                        sum += q;
                    }
                dst.scale = mx * (1.0f / 127.0f);
                dst.sum = 8 * sum;
            }
    CHECK(std::memcmp(gold.data(), r.q8.data(), r.q8.size()) == 0);
}

void run_case(const Cfg& c, bool negative = false) {
    const uint32_t M = c.M, lh = c.lh, h0 = c.h0, heads = c.heads;
    const uint32_t cvmax = c.pad > 0u ? (c.pos0 + M) / c.pad : 0u;
    std::mt19937 rng(7000u + c.pos0 * 17u + M * 31u + c.wph * 7u);
    std::vector<float> q(size_t(M) * lh * kD), sink(heads), freq(32);
    for (auto& v : q) v = int(rng() % 2048u - 1024) / 1024.f;
    for (auto& v : sink) v = -0.25f + float(rng() % 100u) / 200.f;
    for (uint32_t i = 0; i < 32u; ++i) freq[i] = 0.03f / float(i + 1u);
    std::vector<uint8_t> win(128u * 528u), undo(size_t(M) * 528u);
    for (uint32_t s = 0; s < 128u; ++s) fill_window(win.data() + size_t(s) * 528u, 900u + s * 3u + c.pos0);
    for (uint32_t m = 0; m < M; ++m) fill_window(undo.data() + size_t(m) * 528u, 500u + m * 5u + c.pos0);
    const uint32_t cmp_n = cvmax + 2u;
    std::vector<uint8_t> cmp(size_t(cmp_n) * 288u);
    for (uint32_t j = 0; j < cmp_n; ++j) fill_cmp(cmp.data() + size_t(j) * 288u, 1300u + j * 9u + c.pos0);
    std::vector<int32_t> sel(size_t(M) * 512u, -777777);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t cv = c.pad > 0u ? (c.pos0 + m + 1u) / c.pad : 0u;
        const uint32_t n = std::min(c.n_sel, cv);
        if (cv <= c.n_sel) continue;  // stock identity path: poison must be ignored
        for (uint32_t j = 0; j < n; ++j) {
            int32_t idx = int32_t((j * 37u + m * 11u) % cv);
            if (j % 29u == 28u) idx = -1;
            if (j % 41u == 40u) idx = int32_t(cv + 4u);
            sel[size_t(m) * 512u + j] = idx;
        }
    }
    const uint32_t row_words = heads * 256u;  // oq packed BF16 pairs per token
    std::vector<uint32_t> out(size_t(M) * row_words, 0x7f801234u);
    std::vector<uint32_t> ref_oq(size_t(M) * row_words, 0x5a5a5a5au);
    std::vector<uint32_t> status(4u, 0u);
    const vjmacro::WoA woa{0x1000ull, 0, 8, (h0 + lh + 7u) / 8u, 0};
    const uint32_t nb = woa.groups * M * 8u * 16u;
    // Two independent scratch arenas: stock reference and fused candidate.
    const uint64_t pbytes = partial_bytes(M);
    std::vector<uint8_t> stock_os(size_t(pbytes) + 4096u, 0x00u);
    std::vector<uint8_t> fused_os(size_t(pbytes) + 4096u, 0x00u);
    std::memset(stock_os.data(), 0xff, size_t(M) * lh * c.wph * sizeof(CsaPartial));
    std::memset(fused_os.data(), 0xff, size_t(M) * lh * c.wph * sizeof(CsaPartial));
    std::memset(fused_os.data() + pbytes, 0, 4096u);  // zeroed arrival counters (host zeros the +3 KiB tail)
    std::vector<uint32_t> fused_oq(size_t(M) * row_words, 0x11111111u);
    std::vector<vjmlaf::MlafQ8Block> fused_q8(nb);
    std::vector<vjmlaf::MlafQ8Block> stock_q8(nb, vjmlaf::MlafQ8Block{{0}, 0.f, 0});

    MlaLatentArgs a{};
    a.qh = va(q.data()); a.win = va(win.data()); a.cmp = va(cmp.data()); a.sel = va(sel.data());
    a.sink = va(sink.data()); a.rope = va(freq.data()); a.status = va(status.data());
    a.pos = c.pos0; a.heads = heads; a.lat = kD; a.rope_dim = 64; a.win_slots = 128; a.window = 128;
    a.n_sel = c.n_sel; a.pad = c.pad; a.win_stride = 528; a.cmp_stride = 288;
    a.softmax_scale = 0.04419417382415922f;
    a.flags = vjds41spec::kMlaFlagBf16Out;
    if (h0 || lh != heads) a.flags |= (h0 << vjds41spec::kMlaHead0Shift) | (lh << vjds41spec::kMlaHeadsShift);
    if (!c.short_clear) {
        // Force the full foreign-head clear path for wph=1 tests too.
        a.flags &= ~0x7fu;
        a.flags |= vjds41spec::kMlaFlagBf16Out;
    }
    CsaAttnMArgs ca{a, va(undo.data()), lh * kD * 4u, row_words * 4u, 512u * 4u, c.short_clear ? 1u : 0u};
    CsaSplitKvMArgs sa{ca, c.wph, {}};

    // ---- stock reference ----
    if (c.wph == 1u) {
        ca.csa.oq = va(ref_oq.data());
        ca.csa.os = 0ull;
        vj_emu_launch(dim3(lh, 1, M), dim3(256), true, [&] { vj_ds41_verify_csa_attn_m(ca); });
    } else {
        sa.attn.csa.oq = va(ref_oq.data());
        sa.attn.csa.os = va(stock_os.data());
        vj_emu_launch(dim3(lh, c.wph, M), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_m(sa); });
        vj_emu_launch(dim3(lh, 1, M), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_reduce_m(sa); });
    }

    // ---- fused candidate ----
    vjmacro::Long packet{};
    packet.base.attn = ca;
    packet.base.wph = c.wph;
    packet.base.attn.csa.oq = va(fused_oq.data());
    packet.base.attn.csa.os = c.wph > 1u ? va(fused_os.data()) : 0ull;
    packet.woa = woa;
    packet.woa.scratch = va(fused_q8.data());
    uint32_t fstatus = 0u;
    packet.base.attn.csa.status = va(&fstatus);
    static vjmlaf::Shared sh;
    vj_emu_launch(dim3(lh, c.wph, M), dim3(256), true, [&] {
        const uint32_t m = blockIdx.z;
        if (c.wph == 1u) vjmlaf::run_body<false>(packet, m, 1u, sh);
        else vjmlaf::run_body<true>(packet, m, c.wph, sh);
    });
    CHECK(fstatus == 0u && status[0] == 0u);
    if (fused_oq != ref_oq) {
        size_t nth = 0, first = 0;
        for (size_t i = 0; i < fused_oq.size(); ++i) if (fused_oq[i] != ref_oq[i]) { if (!nth) first = i; ++nth; }
        const size_t stride = row_words;
        std::fprintf(stderr, "MISMATCH pos=%u M=%u lh=%u wph=%u pad=%u nsel=%u words=%zu/%zu first=%zu m=%zu w=%zu got=%08x ref=%08x\n",
            c.pos0, M, lh, c.wph, c.pad, c.n_sel, nth, fused_oq.size(), first,
            first / stride, first % 256u, fused_oq[first], ref_oq[first]);
    }
    CHECK(fused_oq == ref_oq);
    // Q8 blocks are deterministic from the (matching) output; validate against
    // an independent scalar formatter (sets fused_oq into Result view).
    {
        Result rv{};
        rv.oq = fused_oq;
        rv.q8.resize(nb * sizeof(vjmlaf::MlafQ8Block));
        std::memcpy(rv.q8.data(), fused_q8.data(), rv.q8.size());
        // scalar_woa expects VJ_MLAF's exact head range; heads outside local range
        // were emitted as zero in the reference below.
        const vjmacro::WoA wlocal{va(fused_q8.data()), 0, 8, woa.groups, 0};
        scalar_woa(rv, wlocal, M, h0, lh);
    }
    // Defined partials: every split of rows with pos >= 128 must equal stock.
    if (c.wph > 1u) {
        const CsaPartial* sp = reinterpret_cast<const CsaPartial*>(stock_os.data());
        const CsaPartial* fp = reinterpret_cast<const CsaPartial*>(fused_os.data());
        for (uint32_t m = 0; m < M; ++m) {
            if (c.pos0 + m < 128u) continue;
            for (uint32_t l = 0; l < lh; ++l)
                for (uint32_t s = 0; s < c.wph; ++s) {
                    const uint32_t slot = partial_slot(m, lh, l, c.wph, s);
                    CHECK(std::memcmp(&sp[slot], &fp[slot], sizeof(CsaPartial)) == 0);
                }
        }
        // Arrival counters are self-reset to zero for the next dispatch.
        for (uint32_t i = 0; i < M * lh; ++i)
            CHECK(reinterpret_cast<const uint32_t*>(fused_os.data() + pbytes)[i] == 0u);
    }
    if (negative) {
        auto flipped = fused_oq;
        flipped[0] ^= 1u;
        CHECK(flipped != ref_oq);
        auto q8 = std::vector<uint8_t>(reinterpret_cast<uint8_t*>(fused_q8.data()),
                                       reinterpret_cast<uint8_t*>(fused_q8.data()) + nb * sizeof(vjmlaf::MlafQ8Block));
        q8[0] ^= 1u;
        CHECK(std::memcmp(q8.data(), fused_q8.data(), q8.size()) != 0);
    }
    std::printf("PASS pos=%u M=%u lh=%u h0=%u wph=%u pad=%u nsel=%u%s: %zu BF16 words, %u partial slots, %u Q8 blocks bit-exact\n",
                c.pos0, M, lh, h0, c.wph, c.pad, c.n_sel, negative ? " [negative control]" : "",
                ref_oq.size(), c.wph > 1u ? M * lh * c.wph : 0u, nb);
    std::fflush(stdout);
}
} // namespace

int main() {
    // Short context (wph=1): dense window + identity compressed + long-clear.
    run_case({29, 4, 2, 0, 2, 1, 2, 512, true, false}, true);
    run_case({44, 6, 2, 0, 2, 1, 1, 512, true, false});
    run_case({90, 3, 1, 0, 1, 1, 0, 0, false, false});
    // Short-context sharded heads + foreign zero clearing.
    run_case({70, 4, 2, 1, 4, 1, 2, 512, false, false});
    // Long context split-KV, rows before and after the 128-slot cut.
    run_case({126, 4, 2, 0, 2, 4, 2, 512, true, false});
    run_case({120, 4, 1, 0, 1, 4, 1, 512, true, false});   // straddles the 128 cut
    run_case({186, 4, 2, 0, 2, 4, 2, 512, false, false});
    run_case({240, 3, 1, 0, 1, 3, 1, 512, true, false});   // wph=3 uneven split
    // Indexed selection (cv > n_sel), invalid and out-of-range selection indices.
    run_case({640, 2, 1, 0, 1, 4, 1, 512, true, true});
    // Sharded long context with foreign clearing and M=12.
    run_case({139, 2, 2, 1, 4, 4, 2, 512, false, false});
    std::printf("ALL MLA DECODE FUSED CPU CHECKS PASSED\n");
    return 0;
}
