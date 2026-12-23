// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v6.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vjverify;
using Vec = std::array<float, 32>;
struct Block { int8_t code[32]; float scale; int sum; };
static_assert(sizeof(Block) == 40);
float reduce(Vec a) {
    for (unsigned d = 16; d; d >>= 1)
        for (unsigned i = 0; i < d; ++i) a[i] += a[i+d];
    return a[0];
}
Block run(unsigned id, unsigned token, bool shared, bool fused) {
    // Independent scalar vs stripe paths, two projections over all 160 blocks.
    std::mt19937 rng(605 + 19*id + token);
    Vec act{};
    for (unsigned row = 0; row < 32; ++row) {
        Vec acc[2]{};
        for (unsigned b = 0; b < v3::kGuBlocks; ++b) {
            int x[32], perm[32], sum = 0;
            for (unsigned j = 0; j < 32; ++j) {
                x[j] = int(rng()%255)-127;
                sum += x[j];
                perm[shared ? perm_nibble(j) : perm_stripe(j)] = x[j];
            }
            for (auto& a : acc) {
                uint32_t w[4], q[8];
                for (auto& u : w) u = rng();
                q3_lanes(w[0], w[1], w[2], q);
                int d = 0;
                for (unsigned j = 0; j < 32; ++j) {
                    const unsigned col = shared ? q4_elem(j/4, j%4) : q3_elem(j/4, j%4);
                    if (fused) d += perm[j] * (shared ? q4_code(w[col/8], col)+8 : int((q[j/4] >> (8*(j%4))) & 7));
                    else d += x[j] * (shared ? q4_code(w[j/8], j) : int(q3_code(w[0],w[1],w[2],j)));
                }
                const float val = shared ? float(d - (fused ? 8*sum : 0)) : std::fma(-3.125f, float(sum), float(d));
                a[b%32] = std::fma(1.f/4096, val, a[b%32]);
            }
        }
        act[row] = vswiglu(reduce(acc[0]), reduce(acc[1]), 10);
    }
    float mx = 0;
    for (float a : act) mx = std::max(mx, std::abs(a));
    Block out{};
    out.scale = q8_scale(mx);
    for (unsigned j = 0; j < 32; ++j) {
        int c = q8_round(act[j], q8_inv(mx));
        out.code[shared ? perm_nibble(j) : perm_stripe(j)] = int8_t(c);
        out.sum += c;
    }
    return out;
}
void check(unsigned m, unsigned unique, unsigned policy) {
    const unsigned np = m*6;
    std::vector<int> ids(np);
    std::vector<float> p(np), commit(m);
    for (unsigned i = 0; i < np; ++i) {
        ids[i] = unique ? int(i%unique) : -1;
        p[i] = std::ldexp(1.f, -int(i%6));
        commit[i/6] = std::ldexp(1.f, -int(i/6));
    }
    if (policy) {
        vjcoprune::Config cfg{};
        cfg.enabled = true; cfg.max_unique = 10; cfg.w_min = .125f;
        vjcoprune::HostOutput out;
        VJ_CHECK(policy == 1 ? vjcoprune::select_host(ids.data(), p.data(), unique, 6, m, cfg, out) :
            vjcoprune::select_acceptmoe_host(ids.data(), p.data(), commit.data(), unique, 6, m, cfg, out));
        for (unsigned i = 0; i < np; ++i) if (!out.admitted[i]) ids[i] = -1;
    }
    compact::Slot list[37]{};
    const unsigned n = compact::schedule(ids.data(), m, list);
    VJ_CHECK(n == list[0].pad && n <= np+1);
    std::vector<unsigned> writes(m*7*24);
    unsigned last = m;
    for (unsigned wg = 0; wg < compact::kGrid; ++wg)
        for (unsigned t = wg; t < n*24; t += compact::kGrid) {
            const auto& slot = list[t/24];
            const bool shared = t < 24;
            const unsigned own = shared ? (1u<<m)-1 : slot.pad;
            VJ_CHECK(own && own == v5::owner_bits<6>(slot, shared, m));
            for (unsigned i = 0; i < m; ++i) if (own & (1u << i)) {
                if (shared) ++writes[(i*7+6)*24 + t%24];
                for (unsigned s = 0; s < 6; ++s) if (slot.mask(i) & (1u<<s)) {
                    VJ_CHECK(ids[i*6+s] == (shared ? -1 : slot.expert));
                    ++writes[(i*7+s)*24 + t%24];
                }
            }
        }
    for (unsigned k = 1; k < n; ++k) {
        const unsigned count = __builtin_popcount(list[k].pad);
        VJ_CHECK(count <= last); last = count;
    }
    for (auto w : writes) VJ_CHECK(w == 1);
}
}
int main() {
    for (unsigned m = 2; m <= 6; ++m) {
        for (unsigned u : {0u, 1u, 3u, 6u, 10u, 12u, 18u, 24u, 36u}) if (u <= m*6)
            for (unsigned p = 0; p < (u < 6 ? 1u : 3u); ++p) check(m, u, p);
        for (bool shared : {true,false}) {
            const auto ref = run(7, m-1, shared, false);
            auto got = run(7, m-1, shared, true);
            VJ_CHECK(!std::memcmp(&got,&ref,sizeof got));
            got.code[7] ^= 1;
            VJ_CHECK(std::memcmp(&got,&ref,sizeof got));
        }
    }
}
