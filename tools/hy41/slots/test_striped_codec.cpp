// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. Execute the exact Q8 pack and gather kernel bodies in the host
// HIP emulator. Compare per-lane bytes to a scalar definition, including a
// poisoned nonowner scratch record, a partial pool and a stale-page control.
#include "ops/kernels/vj_hy41_index.hip"
#include "ops/kernels/vj_hy41_far.hip"
#undef DI
#undef UN
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sys/mman.h>
#include <vector>

using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
static_assert(kTopPositions == 2048 && kTopPools == 512 && kKvRow == 576 && kPool == 4);
static_assert(std::endian::native == std::endian::little);
constexpr uint32_t ctx = 262144, fmt = far::kFar8;
constexpr size_t stride = 4 * (576 + 2 * 9), tile = 576 * 4;
static_assert(stride == far::record(fmt));
using Image = std::array<uint8_t, stride>;
template<class T> static uint64_t address(const T& v) { return uint64_t(v.data()); }
template<class F, class KA> static void run(F f, const KA& arg, uint32_t groups = 1u) {
    aemu::Kernel k = [f] { KA a; memcpy(&a, aemu::g.args, sizeof a); f(a); };
    for (uint32_t g = 0; g < groups; ++g) aemu::group(k, g, 256, &arg, sizeof arg);
}
static uint16_t half_bits(float f) { return std::bit_cast<uint16_t>(_Float16(f)); }
static int quantum(uint32_t pos, uint32_t d, uint32_t seed) {
    // At least one independent full-scale value in every 64-element group.
    uint32_t x = pos * 0x4ab37u + d * 1193u + seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return d % 64 ? int(x % 255) - 127 : (x & 1 ? 127 : -127);
}
static float scale(uint32_t pos, uint32_t d, uint32_t seed) {
    return float(1u << ((pos + d/64 + seed) % 5)) / 32.f;
}
static uint16_t value(uint32_t pos, uint32_t d, uint32_t seed) {
    return half_bits(quantum(pos, d, seed) * scale(pos, d, seed));
}
static Image encoded(uint32_t pool, uint32_t length, uint32_t seed) {
    Image rec{};
    for (uint32_t j = 0; j < 4; ++j) {
        const auto pos = 4 * pool + j;
        if (pos >= length) break;
        for (uint32_t d = 0; d < 576; ++d)
            rec[4*d + j] = uint8_t(quantum(pos, d, seed));
        for (uint32_t g = 0; g < 9; ++g) {
            const auto v = half_bits(scale(pos, g*64, seed));
            rec[2304 + 8*g + 2*j] = uint8_t(v);
            rec[2305 + 8*g + 2*j] = v >> 8;
        }
    }
    return rec;
}
static void single(uint32_t pos, uint32_t seed, uint64_t& copied, uint64_t& corrupt) {
    const auto pool = pos / 4;
    const auto bytes = far::packed_bytes(ctx, fmt) + 64u;
    auto* mapped = static_cast<uint8_t*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    assert(mapped != MAP_FAILED);
    const auto record = [&](uint32_t p) { assert(p >= 512 && p <= pool); return mapped + stride * (p - 512); };
    std::array<uint32_t,512> chosen;
    std::vector<uint32_t> ids(pool);
    std::iota(ids.begin(),ids.end(),0);
    std::mt19937 rng(seed);
    std::shuffle(ids.begin(),ids.end(),rng);
    std::copy_n(ids.begin(),511,chosen.begin());
    chosen[511] = pool;
    std::vector<uint16_t> home(512*tile), got(515*tile,0x55aa), expected = got;
    for (uint32_t i = 0; i < 512; ++i) {
        const auto p = chosen[i];
        if (p >= 512) {
            const auto rec = encoded(p, pos, seed);
            memcpy(record(p), rec.data(), stride);
        }
        for (uint32_t d = 0; d < 576; ++d)
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t at = 4*p+j;
                const uint16_t v = at <= pos ? value(at,d,seed) : 0;
                expected[i*tile + 4*d + j] = v;
                if (p < 512) home[p*tile + 4*d + j] = v;
            }
    }
    alignas(64) std::array<uint16_t,tile> stage;
    alignas(64) std::array<uint8_t,stride+64> scratch;
    for (uint32_t d = 0; d < 576; ++d)
        for (uint32_t j = 0; j < 4; ++j)
            stage[4*d+j] = value(4*pool+j,d,seed);
    const auto full = encoded(pool,pos+1,seed);
    const uint32_t owner = seed % 3;
    unsigned writers = 0;
    for (uint32_t c = 0; c < 3; ++c) {
        const bool real = c == owner;
        const auto to = real ? uint64_t(mapped) : address(scratch);
        const auto at = real ? pos : 2048 + pos % 4;
        scratch.fill(0x5d);
        const auto before = encoded(pool, pos + unsigned(writers), seed);
        assert(!memcmp(record(pool),before.data(),stride));
        run(vj_hy41_far_pack,far::PackKA{address(stage),to,at,1,fmt,0});
        if (real) ++writers;
        else {
            assert(!memcmp(record(pool),before.data(),stride));
            for (uint32_t i = 0; i < scratch.size(); ++i) {
                const bool changed = i < 2304 ? i % 4 == pos % 4 : i < stride && (i-2304)/2 % 4 == pos % 4;
                assert(scratch[i] == (changed ? full[i] : 0x5d));
            }
        }
    }
    assert(writers == 1 && !memcmp(record(pool),full.data(),stride));
    assert(std::all_of(record(pool)+stride,record(pool)+stride+64,[](uint8_t v){return !v;}));
    const auto gather = [&] {
        std::fill(got.begin(),got.end(),0x55aa);
        run(vj_hy41_far_gather,far::GatherKA{address(home),uint64_t(mapped),address(chosen),address(got),
                                             fmt,far::pools(ctx)},64);
        return got == expected;
    };
    assert(gather());
    copied += 512 * tile * sizeof(uint16_t);
    // A one-bit stale byte in the owner's newest lane must be observable.
    record(pool)[pos%4] ^= 1;
    assert(!gather());
    ++corrupt;
    record(pool)[pos%4] ^= 1;
    std::swap(chosen.front(),chosen[510]);
    assert(!gather());
    ++corrupt;
    assert(munmap(mapped,bytes) == 0);
}
int main() {
    uint64_t copied=0, corrupt=0;
    uint32_t samples=0;
    for (auto pos : {2048u,2049u,2050u,2051u,2176u,2305u,2632u,3496u,
                     190463u,190464u,190467u,190468u,190472u,190476u,258047u,262142u,262143u}) {
        single(pos, 1229+samples, copied, corrupt);
        ++samples;
    }
    std::printf("PASS CPU Q8 owner and nonowner pack, ordered gather, cases=%u bytes=%llu deliberate mismatches=%llu\n",
                samples,(unsigned long long)copied,(unsigned long long)corrupt);
}
