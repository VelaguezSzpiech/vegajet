// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v4.hip"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace v4 = vjdensev4;
namespace dv = vjdensev3;
namespace tb = vjds41trunk_b;

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "%d: %s\n", __LINE__, #x);                                                            \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {
template <uint32_t MaxM> void replay(const dv::Args& a) {
    CHECK(dv::compatible(a));
    switch (a.format) {
    case dv::kW4A4:
        dv::replay<MaxM, dv::kW4A4>(a);
        break;
    case dv::kW4A8:
        dv::replay<MaxM, dv::kW4A8>(a);
        break;
    default:
        dv::replay<MaxM, dv::kQ8>(a);
        break;
    }
}

template <typename T> uint64_t va(const std::vector<T>& v) {
    return reinterpret_cast<uintptr_t>(v.data());
}

// Replay producer and consumer phases separately for every workgroup. The
// arithmetic primitives are intentionally shared, not the v3 row scheduler.
template <uint32_t Width, uint32_t Fmt> void group(const dv::Args& a, uint32_t row0, uint32_t nt) {
    constexpr auto blocks = dv::kBlocks<Fmt>;
    const auto x = tb::tb_make_srd(a.x), xs = tb::tb_make_srd(a.xs);
    const auto w = tb::tb_make_srd(a.w), ws = tb::tb_make_srd(a.ws);
    float acc[256][Width]{};
    const uint32_t nb = a.cols / 32;
    for (uint32_t base = 0; base < nb; base += blocks) {
        dv::Stage<Width, Fmt> stage{};
        const auto count = std::min(nb - base, blocks);
        if (a.flags & dv::kFuseQ) {
            for (uint32_t lane = 0; lane < nt; lane += 8)
                for (uint32_t b = lane / 8; b < count; b += nt / 8)
                    for (uint32_t m = 0; m < a.M; ++m) {
                        uint4 v[8];
                        float mx = 0;
                        for (unsigned l = 0; l < 8; ++l) {
                            v[l] = tb::tb_ld128_cached(x, m * a.x_tok_bytes + (base + b) * 128 + l * 16);
                            mx = std::max(mx, dv::max_abs4(v[l]));
                        }
                        for (unsigned l = 0; l < 8; ++l)
                            dv::store_codes<Width, Fmt>(stage, m, b, l, dv::pack_codes<Fmt>(v[l], mx),
                                                        dv::pack_codes<Fmt>(v[l ^ 1], mx), mx);
                    }
        } else {
            for (unsigned t = 0; t < nt; ++t)
                v4::prequant<Width, Fmt>(a, stage, x, xs, t, base, count);
        }
        for (unsigned t = 0; t < nt && row0 + t / 8 < a.rows; ++t) {
            const unsigned r = row0 + t / 8;
            dv::lane_tile<Width, Fmt>(w, ws, r * (Fmt == dv::kQ8 ? a.cols : a.cols / 2), r * nb * 2, t % 8, base, count,
                                      stage, acc[t]);
        }
    }
    for (unsigned t = 0; t < nt && row0 + t / 8 < a.rows; t += 8)
        for (unsigned m = 0; m < a.M; ++m) {
            for (unsigned d = 4; d; d >>= 1)
                for (unsigned i = 0; i < d; ++i)
                    acc[t + i][m] += acc[t + i + d][m];
            tb::tb_store_f32(a.y, m * (a.y_tok_bytes / 4) + row0 + t / 8, acc[t][m]);
        }
}

template <uint32_t Width> void compare(dv::Args a, bool dual, std::vector<float>& ref, std::vector<float>& got) {
    const auto nt = v4::threads(a.rows);
    const auto n = a.rows / 2, k = a.cols;
    dv::DualArgs d{a.w,
                   a.ws,
                   a.w + n * (a.format == dv::kQ8 ? k : k / 2),
                   a.ws + n * k / 16,
                   a.x,
                   a.xs,
                   a.y,
                   a.y + n * 4,
                   n,
                   a.rows - n,
                   k,
                   a.format,
                   a.flags,
                   a.M,
                   a.x_tok_bytes,
                   a.xs_tok_bytes,
                   a.y_tok_bytes,
                   a.y_tok_bytes};
    const auto grid = dual ? v4::dual_grid(n, a.rows - n) : v4::grid(a.rows);
    for (uint32_t wg = 0; wg < grid; ++wg) {
        const auto p = dual ? v4::select_side(d, wg, nt) : v4::Part{a, wg * (nt / 8)};
        if (a.format == dv::kQ8)
            group<Width, dv::kQ8>(p.args, p.row, nt);
        else if (a.format == dv::kW4A8)
            group<Width, dv::kW4A8>(p.args, p.row, nt);
        else
            group<Width, dv::kW4A4>(p.args, p.row, nt);
    }
    if (dual) {
        d.y_a = va(ref);
        d.y_b = va(ref) + n * 4;
        CHECK(dv::dual_compatible(d));
        dv::replay_dual<Width>(d);
    } else {
        a.y = va(ref);
        replay<Width>(a);
    }
    CHECK(!std::memcmp(ref.data(), got.data(), ref.size() * 4));
    got[0] += 1;
    CHECK(std::memcmp(ref.data(), got.data(), ref.size() * 4));
}

void parity(uint32_t N, uint32_t K, uint32_t format, bool fused) {
    const uint32_t nb = K / 32u;
    const uint32_t stride = (fused                 ? 4u * K
                             : format == dv::kW4A4 ? K / 2u
                                                   : K) +
                            (fused && K == 544 ? 4u : 32u); // also exercise fused dword-only alignment
    const uint32_t sstride = nb * (format == dv::kW4A4 ? 8u : 4u) + 16u;
    const uint32_t ystride = N + 5u;
    std::mt19937 rng(N ^ (K << 8) ^ format);
    // Native row-major planes: packed 2's complement nibbles (W4), signed
    // bytes (Q8), finite half scales. Exercise the entire signed code range.
    std::vector<uint4> w(size_t(N) * (format == dv::kQ8 ? K : K / 2) / 16);
    std::vector<uint4> x(6u * stride / 16u);
    std::vector<float> raw(6u * stride / 4u);
    std::vector<uint16_t> ws(size_t(N) * nb);
    std::vector<float> xs(6u * sstride / 4u);
    auto random_uint4 = [&] {
        const uint32_t a = rng(), b = rng(), c = rng(), d = rng();
        return make_uint4(a, b, c, d);
    };
    for (auto& v : w)
        v = random_uint4();
    for (auto& v : x)
        v = random_uint4();
    for (auto& v : raw)
        v = float(int(rng() % 129u) - 64) / 64.0f;
    std::fill_n(raw.begin(), 32, 0.0f); // zero fused quant block
    for (auto& v : ws)
        v = uint16_t(0x2400u + rng() % 2048u);
    for (auto& v : xs)
        v = float(rng() % 301u) / 32768.0f;

    constexpr float canary = -99999.0f;
    std::vector<float> ref(6u * ystride, canary), got(ref);
    dv::Args a{
        va(w), va(ws), fused ? va(raw) : va(x), fused ? 0u : va(xs), va(got), N, K, format, fused ? dv::kFuseQ : 0u,
        6u,    stride, fused ? 0u : sstride,    ystride * 4u};
    for (a.M = 2; a.M <= 6; ++a.M)
        for (bool dual : {false, true}) {
            if (dual && format == dv::kW4A4) continue;
            std::fill(got.begin(), got.end(), canary);
            std::fill(ref.begin(), ref.end(), canary);
            if (a.M <= 4)
                compare<4>(a, dual, ref, got);
            else
                compare<6>(a, dual, ref, got);
        }
}
} // namespace
int main() {
    static_assert(v4::threads(5728) == 128 && v4::threads(5729) == 256);
    static_assert(v4::dual_grid(1280, 576) == 116 && v4::grid(2112) == 132 && v4::grid(25600) == 800);
    for (auto fmt : {dv::kW4A4, dv::kQ8, dv::kW4A8})
        for (bool fuse : {false, true}) {
            parity(35, 544, fmt, fuse);
            parity(33, 3104, fmt, fuse);
            parity(5731, 1056, fmt, fuse);
        }
    std::puts("v4 vs v3 bit-exact: M=2..6, both WG sizes, three codecs + dual, fused and prequant");
}
