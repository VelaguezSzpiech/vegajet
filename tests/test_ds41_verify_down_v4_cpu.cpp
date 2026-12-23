// SPDX-License-Identifier: AGPL-3.0-only
// Replay the v3 slot result versus v4's banked, hoisted three-stripe stream.
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "tests/test_common.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vjverify::downv3;
namespace d4 = vjverify::downv4;
constexpr unsigned E = 36, Mmax = 6, K = kBlocks, Slots = kSlots, R = kRouted;
struct Block { uint32_t q[4]; uint16_t scale, zp; };
struct X { std::array<int8_t, 32> q, stripe, nibble; int sum; float scale; };
using Row = std::array<Block, K>;
using Act = std::array<X, K>;
using Ed = std::array<std::array<float, Slots>, Mmax>;
using Out = std::array<float, Mmax>;

float madd(bool shared, const Block& w, const X& x, float acc, bool striped) {
    int dot = 0;
    uint32_t lanes[8];
    if (!shared && striped) vjverify::q3_lanes(w.q[0], w.q[1], w.q[2], lanes);
    for (unsigned j = 0; j < 32; ++j) {
        const unsigned p = shared ? vjverify::perm_nibble(j) : vjverify::perm_stripe(j);
        if (!striped) {
            const int code = shared ? vjverify::q4_code(w.q[j/8], j) : vjverify::q3_code(w.q[0], w.q[1], w.q[2], j);
            dot += code * x.q[j];
        } else if (shared) {
            const unsigned v = (w.q[j/8] >> (4*(j%8))) & 15u;
            dot += int(v ^ 8) * x.nibble[p];
        } else {
            dot += int((lanes[p/4] >> (8*(p%4))) & 255) * x.stripe[p];
        }
    }
    if (shared && striped) dot -= 8*x.sum;
    const float v = shared ? float(dot) : std::fma(-vjverify::f16_to_f32(w.zp), float(x.sum), float(dot));
    return std::fma(vjverify::f16_to_f32(w.scale)*x.scale, v, acc);
}

float gemv(const Row& w, const Act& x, bool shared, bool v4) {
    float a[8]{};
    for (unsigned b = 0; b < 8; ++b) {
        if (v4) {
            const auto w0 = w[b], w1 = w[b+8], w2 = w[b+16];
            a[b] = madd(shared, w0, x[b], 0.f, true);
            a[b] = madd(shared, w1, x[b+8], a[b], true);
            a[b] = madd(shared, w2, x[b+16], a[b], true);
        } else {
            for (unsigned k = b; k < K; k += 8) a[b] = madd(shared, w[k], x[k], a[b], false);
        }
    }
    for (unsigned s : {4u, 2u, 1u}) for (unsigned j = 0; j < s; ++j) a[j] += a[j+s];
    return a[0];
}

Out combine(const Ed& ed, unsigned m, bool v4) {
    Out out{};
    for (unsigned i = 0; i < m; ++i) {
        const auto& s = ed[i];
        if (v4) out[i] = vjverify::combine7(s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
        else {
            out[i] = s[0];
            for (unsigned j = 1; j < Slots; ++j) out[i] += s[j];
        }
    }
    return out;
}

bool route(const std::vector<int32_t>& ids, const std::vector<float>& w, unsigned M, unsigned flag,
           vjcoprune::HostOutput& o) {
    const float commits[]{1.f, .2f, .8f, .4f, .1f, 0.f};
    vjcoprune::Config cfg;
    cfg.enabled = flag != 0; cfg.k_min = 2; cfg.w_min = .1f; cfg.max_unique = 8;
    if (flag == vjcoprune::kFlagAcceptMoe) return vjcoprune::select_acceptmoe_host(ids.data(), w.data(), commits, E, R, M, cfg, o);
    return vjcoprune::select_host(ids.data(), w.data(), E, R, M, cfg, o);
}

// Invalid expert validation precedes staging and stores in both variants.
bool aborts(const std::vector<int32_t>& ids, const std::vector<float>& w, bool selection, bool v4) {
    for (unsigned p = 0; p < ids.size(); ++p) {
        if (v4 ? d4::invalid_expert(ids[p], w[p], selection, E) :
                 (selection || w[p] != 0.f) && ids[p] >= int(E)) return true;
    }
    return false;
}

void parity() {
    std::mt19937 rng(392);
    // Distinct activation rows for duplicates make first-admitted-slot order observable.
    std::array<Act, Mmax*Slots> acts{};
    std::array<Row, E+1> matrix{};
    for (auto& a : acts) for (auto& b : a) {
        b.scale = float(2 + rng()%31) / 257;
        for (unsigned j = 0; j < 32; ++j) {
            const auto q = int8_t(int(rng()%256)-128);
            b.q[j] = b.stripe[vjverify::perm_stripe(j)] = b.nibble[vjverify::perm_nibble(j)] = q;
            b.sum += q;
        }
    }
    for (auto& w : matrix) for (unsigned k = 0; k < K; ++k) {
        auto& b = w[k];
        for (auto& q : b.q) q = rng();
        b.zp = k%2 ? w[k-1].zp : uint16_t(0x4100 + rng()%400);
        b.scale = k%2 ? w[k-1].scale : uint16_t(0x2100 + rng()%700);
    }
    bool repeated_bank = false, pruned_cp = false, pruned_am = false;
    for (unsigned M = 1; M <= Mmax; ++M) for (unsigned shape : {0u, 12u, 20u, 24u}) {
        std::vector<int32_t> ids(M*R);
        std::vector<float> raw(M*R);
        for (unsigned p = 0; p < M*R; ++p) {
            ids[p] = shape ? int(p % shape) : int(p%R); // consecutive all-owner groups when shape=0
            raw[p] = 0.53f / float(1 + p%R);
        }
        if (shape) { ids[1] = ids[0]; ids.back() = -1; raw[M*R-2] = 0.f; }
        for (unsigned mode : {0u, vjcoprune::kFlagEnabled, vjcoprune::kFlagAcceptMoe}) {
            vjcoprune::HostOutput o;
            VJ_CHECK(route(ids, raw, M, mode, o));
            if (mode == vjcoprune::kFlagEnabled) pruned_cp |= o.stats.unique_after < o.stats.unique_before;
            if (mode == vjcoprune::kFlagAcceptMoe) pruned_am |= o.stats.unique_after < o.stats.unique_before;
            auto active = [&](unsigned p) { return o.admitted[p] && (mode || raw[p] != 0.f); };
            Ed ref{}, got{};
            uint64_t remaining = 0;
            for (unsigned p = 0; p < M*R; ++p) if (active(p)) {
                remaining |= 1ull << p;
                const unsigned m = p/R;
                unsigned first = m*R;
                while (!active(first) || ids[first] != ids[p]) ++first;
                ref[m][p%R] = gemv(matrix[ids[p]], acts[m*Slots+first%R], false, false)*o.w_hat[p];
            }
            for (unsigned m = 0; m < M; ++m) ref[m][R] = gemv(matrix[E], acts[m*Slots+R], true, false);
            std::array<Act, Mmax+4> bank{};
            unsigned prev = 1;
            do {
                const bool shared = remaining == 0;
                const unsigned e = shared ? E : ids[__builtin_ctzll(remaining)];
                uint64_t peers = 0;
                for (unsigned p = 0; p < M*R; ++p)
                    if ((remaining >> p & 1u) && ids[p] == int(e)) peers |= 1ull << p;
                std::array<uint16_t, Mmax> owners{};
                unsigned n = M;
                for (unsigned m = 0; m < M; ++m) {
                    if (shared) owners[m] = owner(m, 1u << R);
                    else n = compact(peers, m, owners.data());
                }
                const unsigned b = d4::next_bank(prev, n);
                VJ_CHECK(b == 0 || n <= 4);
                repeated_bank |= b == prev;
                prev = b;
                auto* stage = bank.data() + b*M;
                for (unsigned i = 0; i < n; ++i) stage[i] = acts[activation_slot(owners[i])];
                for (unsigned i = 0; i < n; ++i) {
                    const float v = gemv(matrix[e], stage[i], shared, true);
                    const auto m = token_of(owners[i]);
                    for (unsigned s = 0; s < Slots; ++s) if (slots_of(owners[i]) & (1u << s))
                        got[m][s] = shared ? v : v*o.w_hat[m*R+s];
                }
                if (shared) break;
                remaining &= ~peers;
            } while (true);
            const auto want = combine(ref, M, false), out = combine(got, M, true);
            VJ_CHECK(!std::memcmp(ref.data(), got.data(), sizeof ref));
            VJ_CHECK(!std::memcmp(want.data(), out.data(), sizeof want));
            got[M-1][R] += 1.f;
            const auto corrupt = combine(got, M, true);
            VJ_CHECK(std::memcmp(want.data(), corrupt.data(), sizeof want));
            auto bad = ids;
            bad.back() = E;
            for (float w : {1.f, 0.f}) {
                auto bad_w = raw;
                bad_w.back() = w;
                const bool invalid = mode || w != 0.f;
                for (bool v4 : {false, true}) {
                    unsigned status = 0;
                    auto output = out;
                    if (aborts(bad, bad_w, mode, v4)) status = 2; // model sticky store; no partial stores
                    else output = {};
                    VJ_CHECK(status == (invalid ? 2u : 0u));
                    if (invalid) VJ_CHECK(output == out);
                }
            }
        }
    }
    VJ_CHECK(repeated_bank && pruned_cp && pruned_am);
}
} // namespace

int main() {
    parity();
    std::puts("down v4: exact CPU slot/partial replay M=1..6 (plain, CoPrune, AcceptMoE, shared, invalid expert)");
}
