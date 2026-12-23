// SPDX-License-Identifier: AGPL-3.0-only
// Host schedule oracle: a full 32-row output block, all 5120 K values, both projections.
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v6.hpp"
#include "tests/test_common.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <string_view>

namespace {
using namespace vjverify;
constexpr unsigned B = v3::kGuBlocks, K = kVerifyRouted;
struct Q8 { int8_t q[32]; float scale; int sum; };
static_assert(sizeof(Q8) == 40);
struct Weight { uint32_t w[4]; float s, z; };
using Lanes = std::array<float, 32>;
float reduce(Lanes a) {
    for (unsigned d = 16; d; d >>= 1)
        for (unsigned i = 0; i < d; ++i) a[i] += a[i + d];
    return a[0];
}
Q8 quant(Lanes a, bool shared) {
    Q8 q{};
    float mx = 0;
    for (float v : a) mx = std::max(mx, std::abs(v));
    q.scale = q8_scale(mx);
    for (unsigned i = 0; i < 32; ++i) {
        const int c = q8_round(a[i], q8_inv(mx));
        q.q[shared ? perm_nibble(i) : perm_stripe(i)] = int8_t(c);
        q.sum += c;
    }
    return q;
}

template<unsigned MaxM>
void parity(unsigned M, unsigned unique, int policy) {
    const unsigned np = M*K;
    std::vector<int> ids(np);
    std::vector<float> p(np), commit(M);
    for (unsigned i = 0; i < np; ++i) {
        ids[i] = i % unique;
        p[i] = std::ldexp(1.f, -int(i % K));
        commit[i/K] = std::ldexp(1.f, -int(i/K));
    }
    if (policy) {
        vjcoprune::Config cfg{};
        cfg.enabled = true;
        cfg.max_unique = std::max(6u, unique/2);
        cfg.w_min = 0.1f;
        vjcoprune::HostOutput out;
        if (policy == 1) VJ_CHECK(vjcoprune::select_host(ids.data(), p.data(), unique, K, M, cfg, out));
        else VJ_CHECK(vjcoprune::select_acceptmoe_host(ids.data(), p.data(), commit.data(), unique, K, M, cfg, out));
        VJ_CHECK(out.stats.unique_before == unique);
        for (unsigned i = 0; i < np; ++i) if (!out.admitted[i]) ids[i] = -1;
        if (unique == 36) VJ_CHECK(std::count(ids.begin(), ids.end(), -1) > 0);
    }
    std::mt19937 rng(291 + unique + M);
    std::vector<Q8> x(M*B);
    for (auto& a : x) {
        a.scale = (rng()%127 + 1)/8192.f;
        for (auto& c : a.q) { c = int(rng()%255)-127; a.sum += c; }
    }
    std::vector<Q8> ref(M*kVerifySlots), got(ref);
    std::vector<int> writes(ref.size());
    std::vector<Weight> w(2*32*B);
    for (unsigned u = 0; u <= np; ++u) {
        auto slot = v3::make_slot(ids.data(), np, u);
        if (slot.expert < 0) continue;
        bool shared = u == np;
        unsigned own = v5::owner_bits<MaxM>(slot, shared, M);
        for (auto& a : w) {
            for (auto& word : a.w) word = rng();
            a.s = (rng()%64 + 1)/4096.f;
            a.z = 2.f + (rng()%64)/32.f;
        }
        // V5 compacts owners by pair. Reference the split low/high dots by
        // scalar code extraction in the original (unpermuted) K order.
        for (unsigned bits = own; bits;) {
            const bool two = bits & (bits-1);
            unsigned pair = v5::pop_owner_pair<MaxM>(bits);
            for (unsigned h = 0; h <= unsigned(two); ++h) {
                unsigned m = v5::token_for_half(pair, h*32);
                Lanes val{};
                for (unsigned r = 0; r < 32; ++r) {
                    Lanes acc[2]{};
                    for (unsigned b = 0; b < B; ++b) for (unsigned ph = 0; ph < 2; ++ph) {
                        const auto& a = x[m*B+b];
                        const auto& t = w[(ph*32+r)*B+b];
                        int d = 0;
                        for (unsigned j = 0; j < 32; ++j) {
                            int c = shared ? q4_code(t.w[j/8], j) : int(q3_code(t.w[0], t.w[1], t.w[2], j));
                            d += c * a.q[j];
                        }
                        float& z = acc[ph][b%32];
                        z = std::fma(t.s*a.scale, shared ? float(d) : std::fma(-t.z, float(a.sum), float(d)), z);
                    }
                    val[r] = vswiglu(reduce(acc[0]), reduce(acc[1]), 10.f);
                }
                for (unsigned j = 0; j <= K; ++j)
                    if (j == K ? shared : !shared && ids[m*K+j] == slot.expert)
                        ref[m*kVerifySlots+j] = quant(val, shared);
            }
        }
        // V6: one weight unpack per thread/tile, broadcast across set bits.
        Lanes results[2][MaxM]{};
        for (unsigned ph = 0; ph < 2; ++ph) {
            Lanes acc[MaxM][32]{};
            for (unsigned t = 0; t < B/32; ++t) for (unsigned tid = 0; tid < v6::kThreads; ++tid) {
                const unsigned r = v6::row(tid), b = v6::block(tid, t);
                const auto& wt = w[(ph*32+r)*B+b];
                uint32_t words[8];
                if (!shared) q3_lanes(wt.w[0], wt.w[1], wt.w[2], words);
                for (unsigned m = 0; m < M; ++m) if (own & (1u << m)) {
                    const auto& a = x[m*B+b];
                    int d = 0;
                    for (unsigned j = 0; j < 32; ++j) {
                        unsigned p = shared ? perm_nibble(j) : perm_stripe(j);
                        int c = shared ? q4_code(wt.w[j/8], j)+8 : int((words[p/4] >> (8*(p%4))) & 7);
                        d += c * a.q[j];
                    }
                    float& z = acc[m][r][tid%32];
                    z = std::fma(wt.s*a.scale, shared ? float(d-8*a.sum) : std::fma(-wt.z, float(a.sum), float(d)), z);
                }
            }
            for (unsigned m = 0; m < M; ++m) for (unsigned r = 0; r < 32; ++r)
                results[ph][m][r] = reduce(acc[m][r]);
        }
        for (unsigned m = 0; m < M; ++m) if (own & (1u << m)) {
            Lanes val{};
            for (unsigned r = 0; r < 32; ++r) val[r] = vswiglu(results[0][m][r], results[1][m][r], 10.f);
            for (unsigned j = 0; j <= K; ++j) if (j == K ? shared : (slot.mask(m) & (1u << j))) {
                unsigned i = m*kVerifySlots+j;
                got[i] = shared && j < K ? Q8{} : quant(val, shared);
                ++writes[i];
            }
        }
    }
    for (auto n : writes) VJ_CHECK(n == 1);
    VJ_CHECK(!std::memcmp(ref.data(), got.data(), got.size()*sizeof(Q8)));
    got[K].q[9] ^= 1;
    VJ_CHECK(std::memcmp(ref.data(), got.data(), got.size()*sizeof(Q8)));
}
} // namespace

int main() {
    using namespace vegajet::vmds41;
    setenv("VJ_DS41_VERIFY_GU_V6", "true", 1);
    VJ_CHECK(!verify_gu_v6_on());
    setenv("VJ_DS41_VERIFY_GU_V5", "1", 1);
    setenv("VJ_DS41_VERIFY_GU_V6", "1", 1);
    auto objects = verify_gu_objects();
    VJ_CHECK(std::string_view(objects[0]) == "vj_ds41_verify_gu_m4_v3.hsaco");
    VJ_CHECK(std::string_view(objects[2]) == "vj_ds41_verify_gu_m4_v6.hsaco");
    VJ_CHECK(std::string_view(objects[3]) == "vj_ds41_verify_gu_m6_v6.hsaco");
    for (unsigned m = 2; m <= 6; ++m) for (unsigned n : {6u, 12u, 24u, 36u}) if (n <= m*K)
        for (int policy : {0, 1, 2}) {
            if (m <= 4) parity<4>(m, n, policy);
            else parity<6>(m, n, policy);
        }
}
