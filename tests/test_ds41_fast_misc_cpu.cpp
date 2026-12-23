// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for VJ_DS41_FAST_MISC=1: the fast fp4_row lane-group quantiser and the
// cached-key / 64-lane-threshold idx_select mirror must be bit-identical to the original kernels on
// every shape (including n > the 4096-key cache, candidate-mask builds, level-2 masks and ties).
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

void run_fp4_case(uint32_t rows, uint32_t dim, uint32_t mode, uint32_t stride) {
    std::mt19937 rng(0x41u + rows * 131u + dim * 17u + mode * 3u + stride);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> src(size_t(rows) * dim);
    for (auto& v : src) v = nd(rng);
    if (src.size() >= 8) {
        src[0] = 0.0f; src[1] = -0.0f; src[2] = 1e-30f; src[3] = -1e-30f;
        src[4] = 1e6f; src[5] = -1e6f; src[6] = 6.0f; src[7] = 0.25f;
    }
    const uint32_t row_bytes = mode == 0u ? dim * 4u : (dim >> 1) + (dim >> 4);
    const uint32_t eff_stride = mode == 1u ? (stride ? stride : row_bytes) : dim * 4u;
    std::vector<uint8_t> a(size_t(rows) * eff_stride, 0xA5u), b(size_t(rows) * eff_stride, 0xA5u);
    vj_ds41_cpu_fp4_row(src.data(), a.data(), rows, dim, mode, stride);
    vj_ds41_cpu_fp4_row_fast(src.data(), b.data(), rows, dim, mode, stride);
    CHECK(a == b);
}

void run_select_case(uint32_t n, uint32_t flags, uint32_t bs, uint32_t kblocks, uint32_t seed, int kind) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> score(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (kind == 0) score[i] = nd(rng);
        else if (kind == 1) score[i] = float(int(rng() % 5) - 2);
        else if (kind == 2) score[i] = (i % 13u == 0u) ? -std::numeric_limits<float>::infinity() : 0.0f;
        else score[i] = (i % 7u == 0u) ? std::numeric_limits<float>::quiet_NaN() : nd(rng);
    }
    std::vector<uint8_t> mask_init(n, 0);
    if (flags & 2u) {
        for (uint32_t i = 0; i < n; ++i) mask_init[i] = (rng() % 100u < 30u) ? 1u : 0u;
    }
    std::vector<int32_t> sel_a(512, -7), sel_b(512, -9), sel_ref(512, -11);
    std::vector<uint8_t> mask_a = mask_init, mask_b = mask_init, mask_ref = mask_init;
    vj_ds41_cpu_idx_select(score.data(), sel_ref.data(), mask_ref.data(), n, flags, bs, kblocks);
    vj_ds41_cpu_idx_select(score.data(), sel_a.data(), mask_a.data(), n, flags, bs, kblocks);
    vj_ds41_cpu_idx_select_fast(score.data(), sel_b.data(), mask_b.data(), n, flags, bs, kblocks);
    CHECK(sel_b == sel_ref);
    CHECK(mask_b == mask_ref);
    CHECK(sel_b == sel_a);
    CHECK(mask_b == mask_a);
}

}  // namespace

int main() {
    for (uint32_t mode : {0u, 1u}) {
        for (uint32_t dim : {32u, 64u, 128u, 512u}) {
            if (mode == 1u && dim == 32u) continue;
            for (uint32_t rows : {1u, 2u, 5u, 32u}) {
                run_fp4_case(rows, dim, mode, mode == 1u ? 0u : 0u);
                if (mode == 1u) run_fp4_case(rows, dim, mode, (dim >> 1) + (dim >> 4) + 16u);
            }
        }
    }
    for (uint32_t n : {0u, 1u, 3u, 17u, 511u, 512u, 513u, 640u, 1024u, 4096u, 4097u, 16484u}) {
        for (int kind = 0; kind < 4; ++kind) {
            run_select_case(n, 0u, 8u, 2048u, 0x100u + n + uint32_t(kind), kind);
        }
        for (uint32_t kblocks : {1u, 4u, 2048u}) {
            run_select_case(n, 1u, 8u, kblocks, 0x200u + n + kblocks, 0);
            run_select_case(n, 1u, 8u, kblocks, 0x300u + n + kblocks, 2);
        }
        if (n > 0u) {
            run_select_case(n, 2u, 8u, 2048u, 0x400u + n, 0);
            run_select_case(n, 2u, 8u, 2048u, 0x500u + n, 1);
            run_select_case(n, 3u, 8u, 4u, 0x600u + n, 0);
        }
    }
    for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
        run_select_case(137u, 1u, bs, 8u, 0x700u + bs, 0);
        run_select_case(137u, 2u, bs, 8u, 0x800u + bs, 1);
    }
    if (fails) { std::printf("test_ds41_fast_misc_cpu: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_fast_misc_cpu: PASS");
    return 0;
}
