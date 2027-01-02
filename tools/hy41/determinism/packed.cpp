// SPDX-License-Identifier: AGPL-3.0-only
// Compile only with the repository's CPU workgroup emulator.
#define main unused_pre_far_suite
#include "tests/test_hy41_pre_far.cpp"
#undef main
#include "tools/hy41_determinism.hpp"
#include <cassert>
extern "C" uint32_t expert_bits(uint32_t row, float pad1, float pad2, uint32_t* width);

static uint32_t run(uint32_t fmt, uint32_t n, bool stale, bool reset) {
    // All three sampled rows belong to a real 64/128-row reader tile. Their
    // attention is independent across y, so only those workgroups are run.
    // Every selected history pool is fully initialized, with zero latents.
    const uint32_t end = ((n + 63) / 64) * 64;
    assert(n % 4 == 1 && end >= n + 2);
    std::vector<uint8_t> buf(far::packed_bytes(end, fmt));
    std::vector<uint16_t> stage(kPool * kKvRow);
    const auto pack = [&](uint32_t count) {
        launch(vj_hy41_far_pack, far::PackKA{at(stage), at(buf), n-1, count, fmt, 0}, 1);
    };
    if (stale) {
        // A previous longer request left valid, finite bytes in this pool.
        stage[1] = stage[2] = tohalf(1.f);
        pack(3);
        stage[1] = stage[2] = 0;
    }
    const auto region = diagnostic::padded_span(n, fmt);
    if (reset) std::fill_n(buf.begin() + region.offset, region.bytes, uint8_t(0));
    pack(1);
    constexpr uint32_t nh = 4;
    std::vector<uint16_t> home(kTopPositions * kKvRow);
    std::vector<float> qh(nh * kKvRow * 32), sinks(nh), lat(nh * kKvRank * 32);
    std::vector<uint32_t> sel(3 * kTopPools);
    for (uint32_t r = 0; r < 3; ++r) {
        for (uint32_t i = 0; i < kTopPools - 1; ++i) sel[r * kTopPools + i] = i;
        sel[(r + 1) * kTopPools - 1] = (n-1) / kPool;
    }
    launch(fmt == far::kFar5 ? vj_hy41_pre_far_attend5 : vj_hy41_pre_far_attend8,
           far::PreAttendKA{at(qh), at(home), at(buf), at(sinks), at(sel), at(lat),
                            n-1, nh, fmt, far::pools(end)}, 1, 3, 512);
    assert(!bad && lat[0] == 0.f && std::isfinite(lat[1]) && std::isfinite(lat[2]));
    const bool dirty = stale && !reset;
    assert((lat[1] > 0) == dirty && (lat[2] > 0) == dirty);
    uint32_t tile = 0;
    const auto bits = expert_bits((n - 1) % 128, lat[1], lat[2], &tile);
    assert(tile == (dirty ? 4u : 1u));
    std::printf("n=%u kv=Q%u predecessor=%d reset=%d real=%g padded=%.9g,%.9g tile=%u expert=%08x\n",
                n, fmt == far::kFar5 ? 5 : 8, int(stale), int(reset), lat[0], lat[1], lat[2], tile, bits);
    return bits;
}

int main() {
    for (uint32_t fmt : {far::kFar5, far::kFar8}) {
        for (uint32_t n : {2633u,3497u}) {
            const auto cold = run(fmt, n, false, false);
            const auto warm = run(fmt, n, true, false);
            const auto cleared = run(fmt, n, true, true);
            assert(cold != warm && cold == cleared);
        }
    }
    puts("PASS CPU kernel counterexample on synthetic inputs. No checkpoint or GPU result.");
}
