// SPDX-License-Identifier: AGPL-3.0-only
// Standalone differential test, from the repository root (no HIP runtime):
// git show 5ab7ef2c:ops/kernels/vj_ds41_verify_csa_attn_m.hiph > reference.hiph
// clang++ -std=c++17 -ffp-contract=off -pthread -I. -Iops/kernels tests/test_ds41_verify_attn_pipeline_cpu.cpp -o oracle
// ./oracle
#include "tests/ds41_olora_emu_shim.h"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using csa_gci32 = const int32_t;
struct alignas(8) float2 {
    float x, y;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
float csa_e4m3_scaled8(unsigned x) {
    return vj_csa::e4m3_dec(x) / 256.f;
}
float csa_exp_le0(float x) {
    return x < -87.f ? 0.f : std::exp(x);
}
void csa_load_row8(csa_gcu8* row, bool win, unsigned lane, const float* e4, const float* e2, float* kv) {
    const float s = win ? vj_csa::e8m0_dec(row[512 + lane / 4]) * 256.f : vj_csa::e4m3_dec(row[256 + lane / 2]);
    for (unsigned i = 0; i < 8; ++i) {
        unsigned d = 8 * lane + i;
        kv[i] = s * (win ? e4[row[d]] : e2[(row[d / 2] >> (4 * (d % 2))) & 15]);
    }
}
namespace vjmla {
// Three wave rendezvous per dot, as in test_ds41_verify_batch_attn.cpp.
float wave_sum64(float v) {
    unsigned t = threadIdx.x;
    auto& b = *vj_emu_wave[t / 64];
    vj_emu_shfl[t] = v;
    b.wait();
    if (!(t % 64)) {
        float* p = vj_emu_shfl + t;
        for (unsigned mask : {16, 8, 4, 2, 1, 32})
            for (unsigned i = 0; i < 64; ++i)
                if (!(i & mask)) p[i ^ mask] = (p[i] += p[i ^ mask]);
    }
    b.wait();
    float r = vj_emu_shfl[t];
    b.wait();
    return r;
}
} // namespace vjmla
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"
// Rename the C entry points too: namespace scope alone does not isolate extern C.
#define vj_ds41_verify_csa_attn_m ref_short
#define vj_ds41_verify_csa_splitkv_m ref_split
#define vj_ds41_verify_csa_splitkv_reduce_m ref_reduce
namespace baseline {
#include "reference.hiph"
}
#undef vj_ds41_verify_csa_attn_m
#undef vj_ds41_verify_csa_splitkv_m
#undef vj_ds41_verify_csa_splitkv_reduce_m

using namespace vjds41verifyattn;
static void check(unsigned pos, unsigned M, unsigned splits, unsigned cap) {
    std::mt19937 rng(pos + M);
    std::vector<float> q(M * 512), freq(32);
    for (auto& f : q)
        f = (int(rng() % 2049) - 1024) / 2048.f;
    for (auto& f : freq)
        f = (rng() % 200) / 1024.f;
    std::vector<uint8_t> ring(128 * 528), undo(M * 528), cmp(288 * ((pos + M) / 2 + 1));
    for (auto* buf : {&ring, &undo}) {
        for (unsigned i = 0; i < buf->size(); ++i)
            (*buf)[i] = i % 528 < 512 ? (rng() % 127 | (rng() & 128)) : 118 + rng() % 5;
    }
    for (unsigned i = 0; i < cmp.size(); ++i)
        cmp[i] = i % 288 < 256 ? rng() : 24 + rng() % 30;
    std::vector<int32_t> sel(M * 512);
    for (auto& i : sel)
        i = int(rng() % (pos / 2 + 4)) - 1;
    unsigned status = 0;
    float sink = -0.2f;
    CsaSplitKvMArgs args{};
    auto& c = args.attn;
    auto& a = c.csa;
    a.qh = uintptr_t(q.data());
    a.win = uintptr_t(ring.data());
    a.cmp = uintptr_t(cmp.data());
    a.sel = uintptr_t(sel.data());
    a.sink = uintptr_t(&sink);
    a.rope = uintptr_t(freq.data());
    a.status = uintptr_t(&status);
    a.pos = pos;
    a.heads = 1;
    a.lat = 512;
    a.rope_dim = 64;
    a.win_slots = a.window = 128;
    a.n_sel = cap;
    a.pad = 2;
    a.win_stride = 528;
    a.cmp_stride = 288;
    a.softmax_scale = 0.0441941738f;
    a.flags = vjds41spec::kMlaFlagBf16Out;
    c.undo = uintptr_t(undo.data());
    c.q_stride = c.sel_stride = 2048;
    c.out_stride = 1024;
    c.ultra_short = 1;
    args.wph = splits;
    std::vector<CsaPartial> scratch(M * splits), gold(M * splits);
    std::vector<unsigned> out(M * 256), ref(M * 256);
    for (bool old : {true, false}) {
        auto& dst = old ? ref : out;
        auto& tmp = old ? gold : scratch;
        std::memset(tmp.data(), 0xff, tmp.size() * sizeof(CsaPartial));
        std::memset(dst.data(), old ? 0xaa : 0xbb, dst.size() * 4);
        a.oq = uintptr_t(dst.data());
        a.os = uintptr_t(tmp.data());
        if (splits == 1) {
            vj_emu_launch(dim3(1, 1, M), 256, true, [&] {
                if (old)
                    baseline::ref_short(c);
                else
                    vj_ds41_verify_csa_attn_m(c);
            });
        } else {
            vj_emu_launch(dim3(1, splits, M), 256, true, [&] {
                if (old)
                    baseline::ref_split(args);
                else
                    vj_ds41_verify_csa_splitkv_m(args);
            });
            vj_emu_launch(dim3(1, 1, M), 256, true, [&] {
                if (old)
                    baseline::ref_reduce(args);
                else
                    vj_ds41_verify_csa_splitkv_reduce_m(args);
            });
        }
    }
    const auto exact = [&] {
        return !status && out == ref && !std::memcmp(scratch.data(), gold.data(), gold.size() * sizeof(CsaPartial));
    };
    if (!exact()) {
        std::fprintf(stderr, "mismatch pos=%u M=%u splits=%u status=%u\n", pos, M, splits, status);
        std::exit(1);
    }
    if (splits > 1) {
        reinterpret_cast<unsigned char*>(scratch.data())[0] ^= 1;
        if (exact()) std::abort();
        reinterpret_cast<unsigned char*>(scratch.data())[0] ^= 1;
    }
    out[0] ^= 1;
    if (exact()) std::abort();
    std::printf("PASS pos=%u M=%u splits=%u cap=%u: %zu BF16, scratch byte-exact; bit flip rejected\n", pos, M, splits,
                cap, out.size() * 2);
    std::fflush(stdout);
}
int main() {
    check(29, 4, 1, 512);
    check(44, 6, 1, 0);
    check(126, 4, 4, 512);
    check(186, 4, 2, 512);
    check(484, 4, 4, 512);
    check(240, 3, 3, 64);
    check(0, 12, 1, 512);
}
