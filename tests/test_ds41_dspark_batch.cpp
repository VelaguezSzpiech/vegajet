// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/vj_dspark_straight_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_router_math.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                       \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
namespace ds = vjdsparkstraight;
namespace {
using Words = std::array<unsigned, 4>;
int nibble(unsigned x) {
    return int(x & 7) - int(x & 8);
}
int dot8(unsigned w, unsigned x, int s) {
    for (unsigned j = 0; j < 8; ++j, w >>= 4, x >>= 4)
        s += nibble(w) * nibble(x);
    return s;
}
Words codes(unsigned seed) {
    Words w;
    for (auto& i : w)
        i = seed = 1664525u * seed + 1013904223u;
    return w;
}
// Independent scalar bit extraction for the four interleaved Q3 fields.
int reference(const Words& w, const Words& x, bool shared) {
    int sum = 0;
    for (unsigned i = 0; i < 32; ++i) {
        unsigned field = i / 8, shift = 4 * (i % 8);
        int a = shared
                    ? nibble(w[field] >> shift)
                    : int(((w[field / 2] >> (shift + 2 * (field % 2))) & 3) | (((w[2] >> (shift + field)) & 1) << 2));
        unsigned j = shared ? i : 16 * (field / 2) + 2 * (i % 8) + field % 2;
        sum += a * nibble(x[j / 8] >> (4 * (j % 8)));
    }
    return sum;
}
int packed(const Words& w, const Words& x, bool shared) {
    if (!shared) return ds::q3_block_dot(w[0], w[1], w[2], x[0], x[1], x[2], x[3], dot8);
    int s = 0;
    for (unsigned i = 0; i < 4; ++i)
        s = dot8(w[i], x[i], s);
    return s;
}
} // namespace
int main() {
    for (unsigned rows = 1; rows <= 5; ++rows)
        for (unsigned live = 2; live <= 3; ++live) {
            unsigned ids[5][3]{};
            float weights[5][3]{};
            std::set<unsigned> active, owners;
            for (unsigned q = 0; q < rows; ++q) {
                float mixes[24]{}, base[24]{}, pre[4], post[4], comb[16], scale[3] = {1, 1, 1};
                vj_ds41::hc_split_sinkhorn(mixes, scale, base, pre, post, comb, 20, 0.f);
                for (unsigned i = 0; i < 4; ++i) {
                    CHECK(pre[i] == .5f && post[i] == 1.f);
                    CHECK(ds::hc_post_lane(comb, i, post[i], float(q), 1, 2, 3, 4) == q + 2.5f);
                }
                // Exactly representable sqrt(softplus(z)) = 9,8,7. Rotate a
                // common expert through different slots and exercise a dead tail.
                unsigned expected[3] = {q % 2 ? 127u : q, q % 2 ? q : 127u, 70u};
                float logits[128]{}, bias[128]{};
                for (unsigned j = 0; j < 3; ++j)
                    logits[expected[j]] = float((9 - j) * (9 - j));
                int out[3];
                const int count = vj_router_wave_host<2, 3>(logits, bias, 128, live, 1, 1, 1, 1, 0, out, weights[q]);
                CHECK(count == int(live));
                for (unsigned j = 0; j < 3; ++j) {
                    ids[q][j] = unsigned(out[j]);
                    CHECK(ids[q][j] == (j < live ? expected[j] : ~0u));
                    CHECK(weights[q][j] == (j < live ? (9.f - j) / (live == 2 ? 17.f : 24.f) : 0.f));
                    if (j < live) active.insert(ids[q][j]);
                }
            }
            // Two independent GU planes and one slot-specific down plane.
            for (unsigned plane = 0; plane < 3; ++plane) {
                int got[5][4]{}, want[5][4]{};
                owners.clear();
                for (unsigned q = 0; q < rows; ++q)
                    for (unsigned j = 0; j < 4; ++j) {
                        if (j >= live && j != 3) continue;
                        const unsigned id = j == 3 ? 128 : ids[q][j];
                        want[q][j] =
                            reference(codes(id + plane * 129), codes(1000 + q * 4 + (plane == 2 ? j : 0)), j == 3);
                    }
                for (unsigned i = 0; i <= rows * 3; ++i) {
                    const bool shared = i == rows * 3;
                    unsigned id = 128;
                    unsigned mask =
                        shared ? 0x11111 : ds::route_mask(rows, i, 3, 128, id, [&](unsigned q) { return ids[q]; });
                    if (!mask) continue;
                    CHECK(owners.insert(id).second);
                    const auto w = codes(id + plane * 129);
                    for (unsigned q = 0; q < rows; ++q) {
                        unsigned slot = (mask >> (4 * q)) & 15;
                        if (!slot) continue;
                        unsigned j = shared ? 3 : slot - 1;
                        CHECK(shared || (j < live && id == ids[q][j]));
                        got[q][j] = packed(w, codes(1000 + q * 4 + (plane == 2 ? j : 0)), shared);
                    }
                }
                CHECK(owners.size() == active.size() + 1);
                CHECK(!std::memcmp(got, want, sizeof got));
                for (unsigned q = 0; q < rows; ++q) {
                    float a = 0, b = 0;
                    for (unsigned j = 0; j < 3; ++j) {
                        a = std::fma(weights[q][j], float(got[q][j]), a);
                        b = std::fma(weights[q][j], float(want[q][j]), b);
                    }
                    CHECK(a + got[q][3] == b + want[q][3]);
                }
                got[0][0] ^= 1;
                CHECK(std::memcmp(got, want, sizeof got) != 0);
            }
        }
}
