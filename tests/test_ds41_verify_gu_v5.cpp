// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle for the V3 logical K lanes vs the V5 owner and weight schedule.
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v5.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string_view>

namespace {
using namespace vjverify;
constexpr uint32_t B = v3::kGuBlocks, K = kVerifyRouted, E = 16, R = 32;
struct Q8 {
    std::array<int8_t, 32> q{};
    float scale = 0;
    int32_t sum = 0;
};
static_assert(sizeof(Q8) == 40);
using Lanes = std::array<float, 32>;

Q8 quant(const Lanes& v, bool pack, bool shared) {
    Q8 q;
    float mx = 0;
    for (float f : v) mx = std::max(mx, std::abs(f));
    const float inv = q8_inv(mx);
    q.scale = q8_scale(mx);
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t p = !pack ? j : shared ? perm_nibble(j) : perm_stripe(j);
        q.q[p] = static_cast<int8_t>(q8_round(v[j], inv));
        q.sum += q.q[p];
    }
    return q;
}

struct Weight { uint32_t w[4]; float s, z; };
float dot(const Weight& w, bool shared, const Q8& x, float acc, bool packed) {
    int32_t d = 0;
    uint32_t lanes[8];
    if (packed && !shared) q3_lanes(w.w[0], w.w[1], w.w[2], lanes);
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t p = !packed ? j : shared ? perm_nibble(j) : perm_stripe(j);
        const uint32_t w4elem = packed ? q4_elem(p / 4u, p % 4u) : j;
        const int c = shared ? q4_code(w.w[w4elem / 8u], w4elem) + (packed ? 8 : 0) :
                      packed ? int((lanes[p / 4u] >> (8u * (p & 3u))) & 7u) :
                               int(q3_code(w.w[0], w.w[1], w.w[2], p));
        d += c * x.q[p];
    }
    return std::fma(w.s * x.scale, shared ? float(d - (packed ? 8 * x.sum : 0)) :
                                          std::fma(-w.z, float(x.sum), float(d)), acc);
}

float reduce(Lanes a) {
    for (uint32_t d = 16; d; d >>= 1)
        for (uint32_t j = 0; j < d; ++j) a[j] += a[j + d];
    return a[0];
}

void parity(uint32_t M, uint32_t want, uint32_t cap, bool fused) {
    std::mt19937 rng(4191u + 73u * M + want);
    std::vector<Q8> x(M * B), packed[2]{x, x};
    for (uint32_t i = 0; i < x.size(); ++i) {
        if (fused) {
            Lanes fp{};
            if (i % 31u) for (auto& f : fp) f = (int(rng() % 257u) - 96) / 32.0f;
            x[i] = quant(fp, false, false);
        } else {
            x[i].scale = i % 31u ? float(rng() % 64u + 1u) / 4096.0f : 0.0f;
            for (auto& c : x[i].q) {
                c = x[i].scale ? static_cast<int8_t>(int(rng() % 255u) - 127) : 0;
                x[i].sum += c;
            }
        }
        packed[0][i] = packed[1][i] = x[i];
        for (uint32_t j = 0; j < 32; ++j) {
            packed[0][i].q[perm_stripe(j)] = x[i].q[j];
            packed[1][i].q[perm_nibble(j)] = x[i].q[j];
        }
    }
    const uint32_t np = M * K;
    std::vector<int32_t> ids(np);
    std::vector<float> p(np);
    for (uint32_t m = 0; m < M; ++m) {
        // Expert 0 spans a rotated cohort, duplicated within each token.
        // Other experts exercise non-canonical and CoPrune-dropped slots.
        const auto main = (m + 1u) % M < want ? 0 : int32_t(m + 1u);
        const int32_t route[K] = {main, main, 8, 9 + int32_t(m), m & 1u ? -1 : 7, 15};
        const float probs[K] = {0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.015625f};
        std::copy_n(route, K, ids.begin() + m * K);
        std::copy_n(probs, K, p.begin() + m * K);
    }
    if (cap) {
        vjcoprune::Config cfg{};
        cfg.enabled = true;
        cfg.k_min = 2;
        cfg.max_unique = cap;
        std::array<bool, E> seen{};
        for (auto id : ids) if (id >= 0) seen[id] = true;
        const bool capped = std::count(seen.begin(), seen.end(), true) > cap;
        cfg.w_min = capped ? 0.0f : 0.25f;
        vjcoprune::HostOutput out;
        VJ_CHECK(vjcoprune::select_host(ids.data(), p.data(), E, K, M, cfg, out));
        if (capped) VJ_CHECK(out.stats.unique_after == cap);
        const auto before = ids;
        for (uint32_t i = 0; i < np; ++i) if (!out.admitted[i]) ids[i] = -1;
        VJ_CHECK(ids != before);
    }
    std::vector<Weight> weights((E + 1u) * 2u * R * B);
    for (auto& w : weights) {
        for (auto& word : w.w) word = rng();
        w.s = float(rng() % 128u + 1u) / 4096.0f;
        w.z = 2.0f + float(rng() % 64u) / 32.0f;
    }
    const auto weight = [&](uint32_t e, uint32_t ph, uint32_t row, uint32_t b) -> const Weight& {
        return weights[((e * 2u + ph) * R + row) * B + b];
    };
    std::vector<Q8> ref(M * kVerifySlots), got(ref);
    std::vector<bool> written(got.size());
    for (uint32_t m = 0; m < M; ++m) for (uint32_t j = 0; j <= K; ++j) {
        const bool shared = j == K;
        const int32_t e = shared ? E : ids[m * K + j];
        Lanes values{};
        if (e >= 0) for (uint32_t r = 0; r < R; ++r) {
            float z[2];
            for (uint32_t ph = 0; ph < 2; ++ph) {
                Lanes a{};
                for (uint32_t b = 0; b < B; ++b)
                    a[b % 32u] = dot(weight(e, ph, r, b), shared, x[m * B + b], a[b % 32u], false);
                z[ph] = reduce(a);
            }
            values[r] = vswiglu(z[0], z[1], 10.0f);
        }
        ref[m * kVerifySlots + j] = quant(values, true, shared);
    }
    bool hit = false;
    for (uint32_t u = 0; u <= np; ++u) {
        const auto slot = v3::make_slot(ids.data(), np, u);
        if (slot.expert < 0) continue;
        const bool shared = u == np;
        const uint32_t e = shared ? E : uint32_t(slot.expert);
        const uint32_t bits = M <= 4 ? v5::owner_bits<4>(slot, shared, M) : v5::owner_bits<6>(slot, shared, M);
        std::vector<uint32_t> owners;
        for (uint32_t mask = bits; mask;) {
            const auto first = static_cast<uint32_t>(__builtin_ctz(mask));
            const auto rest = mask & (mask - 1u);
            const auto pair = M <= 4 ? v5::pop_owner_pair<4>(mask) : v5::pop_owner_pair<6>(mask);
            VJ_CHECK(v5::token_for_half(pair, 0) == first);
            owners.push_back(v5::token_for_half(pair, 0));
            if (rest) {
                VJ_CHECK(v5::token_for_half(pair, 32) == static_cast<uint32_t>(__builtin_ctz(rest)));
                owners.push_back(v5::token_for_half(pair, 32));
            } else VJ_CHECK(v5::token_for_half(pair, 32) == first);
            VJ_CHECK(mask == (rest & (rest - 1u)));
        }
        const auto n = owners.size();
        if (e == 0 || shared) {
            VJ_CHECK(n == (shared ? M : want));
            hit |= e == 0;
        }
        const bool both = !shared && n <= 2u;
        Lanes values[v3::kMaxM]{};
        for (uint32_t r = 0; r < R; ++r) {
            Lanes a[2][v3::kMaxM]{};
            for (uint32_t ph = 0; ph < (both ? 1u : 2u); ++ph) for (uint32_t l = 0; l < 32; ++l) {
                const auto consume = [&](uint32_t b, const Weight& w, const Weight& up) {
                    for (size_t i = 0; i < n; ++i) {
                        const auto& q = packed[shared][owners[i] * B + b];
                        a[ph][i][l] = dot(w, shared, q, a[ph][i][l], true);
                        if (both) a[1][i][l] = dot(up, false, q, a[1][i][l], true);
                    }
                };
                const auto w = [&](uint32_t b) -> const Weight& { return weight(e, ph, r, b); };
                const auto up = [&](uint32_t b) { return both ? weight(e, 1, r, b) : Weight{}; };
                for (uint32_t b = l; b < B - 32u; b += 64u) {
                    const auto next = w(b + 32u), next_up = up(b + 32u);
                    consume(b, w(b), up(b));
                    consume(b + 32u, next, next_up);
                }
                const uint32_t tail = l + B - 32u;
                consume(tail, w(tail), up(tail));
            }
            for (size_t i = 0; i < n; ++i) values[i][r] = vswiglu(reduce(a[0][i]), reduce(a[1][i]), 10.0f);
        }
        for (size_t i = 0; i < n; ++i) {
            const auto code = quant(values[i], true, shared);
            const uint32_t m = owners[i];
            const auto store = [&](uint32_t j, Q8 q) {
                const auto p = m * kVerifySlots + j;
                VJ_CHECK(!written[p]);
                got[p] = q;
                written[p] = true;
            };
            if (shared) store(K, code);
            for (uint32_t j = 0; j < K; ++j) if (slot.mask(m) & (1u << j)) store(j, shared ? Q8{} : code);
        }
    }
    VJ_CHECK(hit && std::all_of(written.begin(), written.end(), [](bool v) { return v; }));
    for (size_t j = 0; j < got.size(); ++j) {
        if (std::memcmp(&got[j], &ref[j], sizeof(Q8)))
            std::fprintf(stderr, "M=%u n=%u cap=%u fused=%d slot=%zu: scale %a vs %a, sum %d vs %d\n",
                         M, want, cap, fused, j, got[j].scale, ref[j].scale, got[j].sum, ref[j].sum);
        VJ_CHECK(std::memcmp(&got[j], &ref[j], sizeof(Q8)) == 0);
    }
    got[K].q[7] ^= 1;
    VJ_CHECK(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Q8)) != 0);
}

void isolation() {
    using namespace vegajet::vmds41;
    unsetenv("VJ_DS41_VERIFY_GU_V4");
    unsetenv("VJ_DS41_VERIFY_GU_WOA_V3");
    for (const char* off : std::array<const char*, 4>{nullptr, "0", "", "10"}) {
        if (off) setenv("VJ_DS41_VERIFY_GU_V5", off, 1);
        else unsetenv("VJ_DS41_VERIFY_GU_V5");
        VJ_CHECK(!verify_gu_v5_on());
        for (const char* object : verify_gu_objects()) VJ_CHECK(!object);
    }
    setenv("VJ_DS41_VERIFY_GU_V5", "0", 1);
    setenv("VJ_DS41_VERIFY_GU_WOA_V3", "1", 1);
    VJ_CHECK(std::string_view(verify_gu_objects()[0]) == "vj_ds41_verify_gu_m4_v3.hsaco");
    VJ_CHECK(!verify_gu_objects()[2]);
    unsetenv("VJ_DS41_VERIFY_GU_WOA_V3");
    setenv("VJ_DS41_VERIFY_GU_V4", "1", 1);
    VJ_CHECK(std::string_view(verify_gu_objects()[0]) == "vj_ds41_verify_gu_m4_v4.hsaco");
    VJ_CHECK(!verify_gu_objects()[2]);
    setenv("VJ_DS41_VERIFY_GU_V5", "1", 1);
    VJ_CHECK(verify_gu_v5_on() && !verify_gu_woa_v3_on());
    const auto objects = verify_gu_objects();
    VJ_CHECK(std::string_view(objects[0]) == "vj_ds41_verify_gu_m4_v3.hsaco");
    VJ_CHECK(std::string_view(objects[1]) == "vj_ds41_verify_gu_m6_v3.hsaco");
    VJ_CHECK(std::string_view(objects[2]) == "vj_ds41_verify_gu_m4_v5.hsaco");
    VJ_CHECK(std::string_view(objects[3]) == "vj_ds41_verify_gu_m6_v5.hsaco");
}
} // namespace

int main() {
    isolation();
    for (uint32_t M = 2; M <= 6; ++M) for (uint32_t n = 1; n <= M; ++n)
        for (uint32_t cap : {0u, 8u, 10u}) for (bool fused : {false, true}) parity(M, n, cap, fused);
    std::puts("GU V5: 120 CPU cases with byte-exact Q8_1 parity against the V3 math and reduction order");
}
