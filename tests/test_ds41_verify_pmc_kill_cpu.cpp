// SPDX-License-Identifier: AGPL-3.0-only
// CPU only: replay the two-bank schedule, fused Q3/Q4 projections, LDS
// layouts and paired HC chains against the original scalar order.
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "tests/test_common.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include <cstdlib>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace v = vjverify;
namespace b = vjburst;
std::mt19937 rng(5102);
float sample() {
    return (int(rng() >> 16) - 32768) / 32768.f;
}
void exact(float a, float b) {
    VJ_CHECK(std::memcmp(&a, &b, sizeof a) == 0);
}

void opt_in() {
    namespace d = vegajet::vmds41;
    constexpr auto key = "VJ_DS41_VERIFY_PMC_KILL";
    unsetenv(key);
    unsetenv("VJ_DS41_VERIFY_SOL_V2");
    unsetenv("VJ_DS41_VERIFY_GU_COMPACT");
    unsetenv("VJ_DS41_Q2_MOE_LAYERS");
    VJ_CHECK(!d::verify_pmc_kill_on() && !d::verify_sol_v2_on() && !d::verify_gu_compact_on());
    for (auto v : {"0", "true", "11", ""}) {
        setenv(key, v, 1);
        VJ_CHECK(!d::verify_pmc_kill_on());
    }
    setenv(key, "1", 1);
    VJ_CHECK(d::verify_pmc_kill_on() && d::verify_sol_v2_on() && d::verify_gu_compact_on());
    unsetenv(key);
    setenv("VJ_DS41_VERIFY_SOL_V2", "1", 1);
    setenv("VJ_DS41_VERIFY_GU_COMPACT", "1", 1);
    VJ_CHECK(!d::verify_pmc_kill_on() && d::verify_sol_v2_on() && d::verify_gu_compact_on());
}

void schedule(unsigned M, unsigned U) {
    const unsigned np = M * 6;
    int ids[72];
    for (unsigned j = 0; j < np; ++j)
        ids[j] = !U ? -1 : U == np ? j : rng() % U;
    if (U == 18 && np == 72) {
        ids[36] = ids[35];
        ids[64] = ids[63];
        ids[71] = -1;
    }
    b::Group ref[73]{};
    unsigned n[72]{};
    for (unsigned i = 0; i <= np; ++i) {
        b::collect(ids, np, i, ref[i]);
        vjpmc::Routes r{};
        for (unsigned j = 0; j < np; ++j)
            if (i == np ? ids[j] < 0 : ids[j] == ids[i]) r.bits[j / 36] |= 1ull << (j % 36);
        const unsigned mask = i == np ? (1u << M) - 1 : ids[i] >= 0 && r.first(i) ? r.owners() : 0;
        VJ_CHECK(ref[i].owners == mask);
        if (mask)
            for (unsigned m = 0; m < M; ++m)
                VJ_CHECK(ref[i].masks[m] == r.slots(m));
        if (i != np) n[i] = __builtin_popcount(mask);
    }
    unsigned total = 1;
    for (unsigned k = 12; k; --k)
        for (unsigned base : {0u, 36u}) {
            uint64_t ballot = 0;
            for (unsigned l = 0; l < 36; ++l)
                if (n[base + l] == k) ballot |= 1ull << l;
            for (unsigned l = 0; l < 36; ++l)
                if (n[base + l] == k)
                    VJ_CHECK(b::rank(ref, np, base + l) == total + __builtin_popcountll(ballot & ((1ull << l) - 1)));
            total += __builtin_popcountll(ballot);
        }
    VJ_CHECK(total == b::rank(ref, np, np));
}

// A raw block is first placed in the existing consumer permutation. The
// reference indexes the unpermuted input, independent of the packed dot.
void gu(unsigned M, bool shared) {
    float old[2][12][32]{}, fused[2][12][32]{};
    for (unsigned k = 0; k < 160; ++k) {
        unsigned w[2][4];
        for (auto& row : w)
            for (auto& val : row)
                val = rng();
        for (unsigned base = 0; base < M; base += 6)
            for (unsigned m = base; m < base + 6 && m < M; ++m) {
                int x[32], packed[32], sum = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    x[i] = int(rng() % 255) - 127;
                    packed[shared ? v::perm_nibble(i) : v::perm_stripe(i)] = x[i];
                    sum += x[i];
                }
                for (unsigned p = 0; p < 2; ++p) {
                    auto q = w[p];
                    unsigned expanded[] = {
                        vjpmc::biased_stripes(q[0], q[2] << 2), vjpmc::biased_stripes(q[0] >> 2, q[2] << 1),
                        vjpmc::biased_stripes(q[1], q[2]), vjpmc::biased_stripes(q[1] >> 2, q[2] >> 1)};
                    int a = 0, d = 0;
                    for (unsigned i = 0; i < 32; ++i) {
                        const int code = shared ? v::q4_code(q[i / 8], i) : int(v::q3_code(q[0], q[1], q[2], i));
                        a += code * x[i];
                        const unsigned j = i / 4, word = shared ? j : (j & 4) + (j % 2) * 2 + ((j / 2) & 1);
                        unsigned bits = (shared ? q : expanded)[j / 2] ^ 0x88888888u;
                        d += int((bits >> (8 * (i % 4) + 4 * (j % 2))) & 15) * packed[4 * word + i % 4];
                    }
                    const float zero = shared ? 8.f : 3.125f;
                    float ref = shared ? float(a) : std::fma(-zero, float(sum), float(a));
                    float got = std::fma(-zero, float(sum), float(d));
                    exact(ref, got);
                    auto& lhs = old[p][m][k % 32];
                    auto& rhs = fused[p][m][k % 32];
                    lhs = std::fma(.00017345f, ref, lhs);
                    rhs = std::fma(.00017345f, got, rhs);
                }
            }
    }
    VJ_CHECK(!std::memcmp(old, fused, sizeof old));
    reinterpret_cast<unsigned char*>(&fused[1][M - 1][31])[0] ^= 1;
    VJ_CHECK(std::memcmp(old, fused, sizeof old)); // deliberate last-token corruption
}

// Replay GU12's two-row-group singleton window against natural-order Q3.
// Compare every accumulator before the unchanged sum32 / SwiGLU epilogue.
void singleton_window() {
    constexpr unsigned B = 160, stride = B * 14, rows = 768;
    for (unsigned M = 7; M <= 12; ++M) {
        for (unsigned group = 0; group < M * 20; ++group)
            for (unsigned half = 0; half < 8; ++half) {
                unsigned xb = group * 8 + half;
                VJ_CHECK(group / 20 == xb / B && group % 20 * 8 + half == xb % B);
            }
        for (unsigned m = 0; m < M; ++m)
            for (unsigned s = 0; s < 7; ++s)
                for (unsigned ob = 0; ob < 24; ++ob)
                    VJ_CHECK(((m * 7 + s) * 24 + ob) < M * 7 * 24);
    }
    std::mt19937 gen(906);
    int x[B][32], packed[B][32], sum[B]{};
    float scale[B];
    for (unsigned b = 0; b < B; ++b) {
        scale[b] = (1 + gen() % 123) / 12345.f;
        for (unsigned e = 0; e < 32; ++e) {
            x[b][e] = int(gen() % 255) - 127;
            packed[b][v::perm_stripe(e)] = x[b][e];
            sum[b] += x[b][e];
        }
    }
    std::vector<unsigned> image[2];
    for (auto& plane : image) {
        plane.resize(rows * stride / 4);
        for (unsigned i = 0; i < plane.size(); ++i)
            plane[i] = i % (stride / 4) < B * 3 ? gen() : 0x40002000u + (gen() % 1024 << 16) + gen() % 1024;
    }
    struct Tuple { unsigned a, b, c, meta; };
    for (unsigned ob = 0; ob < 24; ++ob)
        for (unsigned r : {0u, 16u})
            for (unsigned t = 0; t < 256; ++t) {
                const unsigned lane = t % 32, half = t / 32;
                auto fetch = [&](unsigned p, unsigned j) {
                    unsigned row = (32 * ob + r + j / 5 * 8) * stride + half * stride;
                    unsigned code = row + lane * 12 + (j % 5) * 384;
                    unsigned meta = row + B * 12 + (lane / 2) * 4 + (j % 5) * 64;
                    VJ_CHECK(code + 16 <= row + stride && meta + 4 <= row + stride);
                    const auto* w = image[p].data() + code / 4;
                    return Tuple{w[0], w[1], w[2], image[p][meta / 4]};
                };
                Tuple next[] = {fetch(0, 0), fetch(1, 0)};
                float ref[2]{}, got[2]{};
                for (unsigned j = 0; j < 10; ++j) {
                    const unsigned k = lane + 32 * (j % 5), row = ob * 32 + r + half + (j >= 5 ? 8 : 0);
                    for (unsigned p = 0; p < 2; ++p) {
                        auto cur = next[p];
                        if (j < 9) next[p] = fetch(p, j + 1);
                        const auto* w = image[p].data() + row * (stride / 4);
                        unsigned words[8];
                        v::q3_lanes(cur.a, cur.b, cur.c, words);
                        int a = 0, d = 0;
                        for (unsigned i = 0; i < 32; ++i) {
                            a += x[k][i] * int(v::q3_code(w[k*3], w[k*3+1], w[k*3+2], i));
                            d += packed[k][i] * int((words[i / 4] >> (8 * (i % 4))) & 7);
                        }
                        auto add = [&](unsigned meta, int dot, float acc) {
                            return std::fma(v::f16_to_f32(uint16_t(meta)) * scale[k],
                                            std::fma(-v::f16_to_f32(meta >> 16), float(sum[k]), float(dot)), acc);
                        };
                        ref[p] = add(w[B * 3 + k / 2], a, ref[p]);
                        got[p] = add(cur.meta, d, got[p]);
                        exact(ref[p], got[p]);
                        if (j % 5 == 4) ref[p] = got[p] = 0;
                    }
                }
            }
}

void down_stage() {
    // Each wave-3 octet publishes two owners, not four as in narrow PMC.
    // Check every b128 transaction, including odd high-end stage origins.
    auto banks = [](unsigned stride, unsigned first, unsigned j) {
        unsigned used = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            unsigned word = (first + lane / 4) * stride + 192 + (lane % 4) * 12 + j * 4;
            used |= 15u << (word % 32);
        }
        return __builtin_popcount(used);
    };
    VJ_CHECK(banks(248, 0, 0) == 24); // HEAD: two collisions.
    for (unsigned first = 0; first + 1 < b::width; ++first)
        for (unsigned j = 0; j < 3; ++j) VJ_CHECK(banks(240, first, j) == 32);

    for (unsigned M = 1; M <= b::width; ++M)
        for (unsigned tid = 0; tid < M * 6; ++tid)
            VJ_CHECK(b::down_plane(tid, M) == (tid % 6) * M + tid / 6);
    for (unsigned width : {2u, 3u, 4u, 6u, b::width}) {
        const unsigned capacity = b::down_capacity(width);
        VJ_CHECK(capacity <= b::width);
        for (unsigned prev = 0; prev <= width; ++prev)
            for (unsigned n = 1; n <= width; ++n)
                for (bool high : {false, true}) {
                    const auto old = b::down_stage(0, prev, !high, width);
                    const auto next = b::down_stage(prev, n, high, width);
                    VJ_CHECK(old.first + prev <= capacity && next.first + n <= capacity);
                    // A fast publisher must not clobber a lagging reader,
                    // including the routed -> shared handoff (n == M).
                    unsigned arena[b::width]{};
                    for (unsigned i = 0; i < prev; ++i) arena[old.first + i] = 1;
                    bool overlap = false;
                    for (unsigned i = 0; i < n; ++i) overlap |= arena[next.first + i] != 0;
                    VJ_CHECK(next.retire == overlap);
                    if (width <= 4) VJ_CHECK(!next.retire);
                }
    }
}

void down() {
    // Eight b128 scale/sum writers: two lanes per owner, four owners.
    unsigned old_banks = 0, padded_banks = 0;
    for (unsigned lane = 0; lane < 8; ++lane) {
        old_banks |= 15u << ((lane / 2 * 240 + lane % 2 * 12) % 32);
        padded_banks |= 15u << ((lane / 2 * 248 + lane % 2 * 12) % 32);
    }
    VJ_CHECK(__builtin_popcount(old_banks) == 16 && padded_banks == ~0u);
    using Quad = std::array<unsigned, 4>;
    Quad original[48], tile[48];
    for (auto& q : original)
        for (auto& word : q)
            word = rng();
    for (unsigned j = 0; j < 3; ++j)
        for (unsigned half = 0; half < 2; ++half) {
            unsigned banks = 0, before = 0;
            for (unsigned lane = 0; lane < 8; ++lane) {
                unsigned k = lane + 8 * j, i = vjpmc::down_index(k, half);
                VJ_CHECK(i < 48);
                banks |= 15u << (4 * i % 32);
                before |= 15u << (4 * (2 * k + half) % 32);
                tile[i] = original[2 * k + half];
            }
            VJ_CHECK(__builtin_popcount(before) == 16 && banks == ~0u);
        }
    for (unsigned k = 0; k < 24; ++k)
        for (unsigned half = 0; half < 2; ++half)
            VJ_CHECK(tile[vjpmc::down_index(k, half)] == original[2 * k + half]);
    for (bool shared : {false, true}) {
        float accum[2][8]{};
        for (unsigned k = 0; k < 24; ++k) {
            unsigned w[4], stripe[8];
            for (auto& bits : w)
                bits = rng();
            v::q3_lanes(w[0], w[1], w[2], stripe);
            for (unsigned arm = 0; arm < 2; ++arm) {
                int dot = 0, sum = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    unsigned at = shared ? v::perm_nibble(i) : v::perm_stripe(i);
                    auto& q = arm ? tile[vjpmc::down_index(k, at / 16)] : original[2 * k + at / 16];
                    int x = int8_t(q[at / 4 % 4] >> (8 * (at % 4)));
                    int code = shared ? v::q4_code(w[i / 8], i) : int((stripe[at / 4] >> (8 * (at % 4))) & 7);
                    dot += x * code;
                    sum += x;
                }
                const float val = shared ? float(dot) : std::fma(-3.125f, float(sum), float(dot));
                auto& a = accum[arm][k % 8];
                a = std::fma(0.00017345f, val, a);
            }
        }
        for (auto& lane : accum)
            for (unsigned stride : {4u, 2u, 1u})
                for (unsigned i = 0; i < stride; ++i)
                    lane[i] += lane[i + stride];
        exact(accum[0][0], accum[1][0]);
    }
}

void hc(unsigned M) {
    constexpr unsigned D = 5120, H = 4 * D;
    std::vector<float> h(H), w(2 * H), raw(D), staged(D);
    for (auto& f : w)
        f = sample();
    for (unsigned m = 0; m < M; ++m) {
        for (auto& f : h)
            f = sample();
        const float a = sample(), b = sample(), c = sample(), d = sample();
        for (unsigned i = 0; i < D; ++i)
            raw[i] = std::fma(a, h[i], b * h[D + i]) + std::fma(c, h[2 * D + i], d * h[3 * D + i]);
        for (unsigned t = 0; t < 256; ++t) {
            float chains[2][4]{}, paired[2][4]{};
            for (unsigned r = 0; r < 2; ++r)
                for (unsigned j = 0; j < 4; ++j)
                    for (unsigned i = t * 4 + j; i < H; i += 1024)
                        chains[r][j] = std::fma(h[i], w[r * H + i], chains[r][j]);
            for (unsigned i = t * 4; i < H; i += 1024)
                for (unsigned j = 0; j < 4; ++j) {
                    float x = h[i + j];
                    for (unsigned r = 0; r < 2; ++r)
                        paired[r][j] = std::fma(x, w[r * H + i + j], paired[r][j]);
                }
            VJ_CHECK(!std::memcmp(chains, paired, sizeof paired));
            float lds[2][4], reg[3][4];
            for (unsigned k = 0; k < 5; ++k)
                for (unsigned j = 0; j < 4; ++j) {
                    unsigned i = t * 4 + j + k * 1024;
                    (k < 2 ? lds[k] : reg[k - 2])[j] =
                        vjds41split::collapse(a, b, c, d, h[i], h[D + i], h[2 * D + i], h[3 * D + i]);
                }
            for (unsigned k = 0; k < 5; ++k)
                std::memcpy(&staged[t * 4 + k * 1024], k < 2 ? lds[k] : reg[k - 2], 16);
        }
        VJ_CHECK(!std::memcmp(raw.data(), staged.data(), D * sizeof(float)));
    }
}
} // namespace
int main() {
    opt_in();
    singleton_window();
    down_stage();
    down();
    for (unsigned m = 2; m <= 12; ++m) {
        if (m > 6)
            for (unsigned u : {0u, 1u, 4u, 18u, 6 * m})
                schedule(m, u);
        gu(m, false);
        gu(m, true);
        hc(m);
    }
    std::puts("PMC M2..12: route schedule, GU12 singleton window, packed GU, down tiles and paired HC exact; corruption detected");
}
