// SPDX-License-Identifier: AGPL-3.0-only
// CPU replay of the actual top-6 selector, copy spans, wide owner schedule and slot order.
#include "core/ds41_verify_trunc.hpp"
#include "core/ds41_dispatch_hot.hpp"
#define VJ_VERIFY_M12
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#undef VJ_VERIFY_M12
#include "tests/test_common.hpp"
#include <array>
#include <random>
#include <set>

namespace {
namespace t = vegajet::ds41trunc;
namespace b = vjburst;
namespace v = vjverify;
constexpr unsigned experts = 136, layers = 40;
using Ids = std::array<int32_t, b::pairs>;
using Weights = std::array<float, b::pairs>;
using Row = std::array<float, 8>;
using Output = std::array<Row, b::width>;

Ids mask(Ids ids, unsigned M, unsigned live) {
    v::v3::GuArgs a{};
    a.gu.idx = uintptr_t(ids.data());
    a.gu.M = M;
    std::vector<uint8_t> args(M > 6 ? sizeof a : sizeof a.gu);
    std::memcpy(args.data(), &a, args.size());
    unsigned packets = 0;
    const auto copy = [&](uint64_t dst, uint64_t src, uint32_t bytes) {
        VJ_CHECK(src >= a.gu.idx && src + bytes <= dst && dst + bytes <= a.gu.idx + M * 24);
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes);
        ++packets;
    };
    VJ_CHECK(t::route_copies(args, M, live, copy));
    VJ_CHECK(packets <= 4 && (packets == 0) == (!live || live == M));
    return ids;
}

// One synthetic 32-wide SwiGLU/Q8 block and eight down channels per expert.
// This models routing and slot math, not a trained model or an ISA emulator.
Row project(unsigned e, unsigned m) {
    float x[32], mx = 0;
    for (unsigned j = 0; j < 32; ++j) {
        const float g = (int((e * 53 + m * 17 + j * 7) % 97) - 48) / 17.f;
        const float u = (int((e * 23 + m * 37 + j * 13) % 113) - 56) / 23.f;
        x[j] = v::vswiglu(g, u, 10.f);
        mx = std::max(mx, std::fabs(x[j]));
    }
    Row y{};
    for (unsigned i = 0; i < y.size(); ++i) {
        int dot = 0;
        for (unsigned j = 0; j < 32; ++j) {
            unsigned w = (e + i * 19 + 1) * 2654435761u;
            dot += (int(v::q3_code(w, w * 13, w * 37, j)) - 3) * v::q8_round(x[j], v::q8_inv(mx));
        }
        y[i] = dot * v::q8_scale(mx);
    }
    return y;
}

// Independent short-verify oracle: no dedup or sorting; read only the six
// slots in this row and then the shared contribution.
Row serial(const Ids& ids, const Weights& weights, unsigned m) {
    Row y{};
    for (unsigned j = 0; j < 7; ++j) {
        const auto p = m * 6 + j;
        const auto z = project(j == 6 ? experts : unsigned(ids[p]), m);
        for (unsigned i = 0; i < y.size(); ++i) y[i] += j == 6 ? z[i] : z[i] * weights[p];
    }
    return y;
}

struct Replay { Output y{}; unsigned unique = 0, panels = 0; };
Replay replay(const Ids& ids, const Weights& weights) {
    b::Group tmp[b::pairs + 1]{}, sorted[b::pairs + 1]{};
    for (unsigned p = 0; p <= b::pairs; ++p) b::collect(ids.data(), b::pairs, p, tmp[p]);
    Replay r;
    r.unique = b::rank(tmp, b::pairs, b::pairs) - 1;
    for (unsigned p = 0; p < b::pairs; ++p)
        if (tmp[p].owners) sorted[b::rank(tmp, b::pairs, p)] = tmp[p];
    Row slots[b::width][7]{};
    for (unsigned u = 1; u <= r.unique; ++u) {
        const auto& g = sorted[u];
        r.panels += (__builtin_popcount(g.owners) + 3) / 4; // PMC12 GU streams four owners per panel
        for (unsigned m = 0; m < b::width; ++m) if (g.owners & (1u << m)) {
            const auto y = project(g.expert, m);
            for (unsigned j = 0; j < 6; ++j) if (g.masks[m] & (1u << j))
                for (unsigned i = 0; i < y.size(); ++i) slots[m][j][i] = y[i] * weights[6*m+j];
        }
    }
    for (unsigned m = 0; m < b::width; ++m) {
        auto& z = slots[m];
        z[6] = project(experts, m);
        for (unsigned i = 0; i < z[6].size(); ++i)
            r.y[m][i] = v::combine7(z[0][i], z[1][i], z[2][i], z[3][i], z[4][i], z[5][i], z[6][i]);
    }
    return r;
}

void edges() {
    constexpr auto env = "VJ_DS41_VERIFY_MOE_TRUNC_MASK";
    unsetenv(env);
    VJ_CHECK(!t::enabled());
    setenv(env, "1", 1);
    VJ_CHECK(t::enabled());
    unsetenv(env);
    vegajet::spec_cascade::DsparkConfidenceConfig cfg{true, .12, 2, 5};
    float p[] = {.8f, .5f, .31f, .9f};
    VJ_CHECK(t::live_rows(p, 3, cfg) == 0 && t::live_rows(p, 4, cfg) == 4);
    p[0] = 0;
    VJ_CHECK(t::live_rows(p, 4, cfg) == 3);
    cfg.p_min = 0;
    VJ_CHECK(t::live_rows(p, 4, cfg) == 0);
    auto never = [](uint64_t, uint64_t, uint32_t) { VJ_CHECK(false); };
    VJ_CHECK(!t::route_copies({}, 12, 3, never));
    VJ_CHECK(!t::route_copies(std::vector<uint8_t>(sizeof(v::VerifyGuMArgs)), 12, 3, never));
    using Key = vegajet::vmengine::Ds41VerifyTemplateCache::Key;
    Key a{}, c{};
    a.moe_live_rows = 3;
    VJ_CHECK(!(a == c));
    c.moe_live_rows = 4;
    VJ_CHECK(!(a == c));
    Ids x{};
    for (unsigned j = 0; j < x.size(); ++j) x[j] = j % 6 == 5 ? -1 : int(j);
    for (unsigned M = 2; M <= b::width; ++M) for (unsigned live = 2; live <= M; ++live) {
        const auto y = mask(x, M, live);
        for (unsigned j = 0; j < x.size(); ++j)
            VJ_CHECK(y[j] == x[j >= live*6 && j < M*6 ? (live-1)*6 + j%6 : j]);
    }
}
} // namespace

int main() {
    edges();
    constexpr unsigned cuts[] = {2, 3, 4, 6, 12}; // inclusive last live row, clamped to 11
    unsigned unions[5]{}, panels[5]{};
    std::mt19937 rng(541);
    auto noise = [&]() {
        float x = -3;
        for (int i = 0; i < 6; ++i) x += (rng() >> 8) * 0x1p-24f;
        return x;
    };
    for (unsigned l = 0; l < layers; ++l) {
        Ids ids{};
        Weights w{};
        float logits[b::width][experts], bias[experts]{}, common[experts];
        for (auto& x : common) x = .45f * noise();
        vjds41verifyonepass::Args a{};
        a.logits = uintptr_t(logits); a.bias = uintptr_t(bias); a.n_experts = a.logits_stride = experts;
        a.gate_temp = 1; a.route_scale = 1.5f;
        for (unsigned m = 0; m < b::width; ++m) {
            for (unsigned e = 0; e < experts; ++e) logits[m][e] = common[e] + noise();
            vjds41verifyonepass::cpu::top6(a, m, ids.data() + m*6, w.data() + m*6);
        }
        const auto full = replay(ids, w);
        for (unsigned m = 0; m < b::width; ++m) {
            const auto ref = serial(ids, w, m);
            VJ_CHECK(!std::memcmp(&ref, &full.y[m], sizeof ref));
        }
        for (unsigned i = 0; i < 5; ++i) {
            const unsigned live = std::min(b::width, cuts[i] + 1);
            std::array<float, b::width - 1> probs;
            probs.fill(.95f);
            if (cuts[i] < probs.size()) probs[cuts[i]] = .1f;
            const auto cutoff = t::live_rows(probs.data(), probs.size(), {true, .12, 2, 5});
            const auto limit = t::draft_limit(probs.size(), cutoff);
            VJ_CHECK(limit + 1 == live);
            const auto masked = mask(ids, b::width, cutoff);
            const auto out = replay(masked, w);
            const std::set<int32_t> prefix(ids.begin(), ids.begin() + live*6);
            VJ_CHECK(out.unique == prefix.size() && out.unique <= full.unique);
            VJ_CHECK(!std::memcmp(full.y.data(), out.y.data(), live * sizeof(Row)));
            int32_t draft[12]{}, pred[12]{};
            for (unsigned m = 0; m < b::width; ++m) {
                auto token = [](const Row& x) { return int32_t(std::max_element(x.begin(), x.end()) - x.begin()); };
                draft[m] = token(full.y[m]); pred[m] = token(out.y[m]);
            }
            const auto accepted = t::matches(draft, pred, limit);
            VJ_CHECK(accepted + 1 == live && pred[accepted] == draft[accepted]);
            pred[1] ^= 1;
            VJ_CHECK(t::matches(draft, pred, limit) == 1);
            if (!l && !i) { // Off-by-one negative control: overwrite the required bonus row.
                auto bad = replay(mask(ids, b::width, live - 1), w);
                VJ_CHECK(std::memcmp(&full.y[live-1], &bad.y[live-1], sizeof(Row)));
            }
            unions[i] += out.unique; panels[i] += out.panels;
        }
    }
    constexpr uint64_t matrix = uint64_t(v::kVerifyDim) * v::kVerifyInter / 32 * 14;
    for (unsigned i = 0; i < 5; ++i) {
        const auto saved = unions[4] - unions[i];
        std::printf("k=%u union=%u/%u mean=%.3f reduction=%.2f%% GU_panels=%u saved_B/rank=%llu PMC_B/rank=%llu\n",
            cuts[i], unions[i], layers, double(unions[i])/layers, 100.*saved/unions[4], panels[i],
            3ull*matrix*saved, 1ull*matrix*(saved + 2*(panels[4]-panels[i])));
    }
    VJ_CHECK(unions[1]*10 >= unions[4]*4 && unions[1]*10 <= unions[4]*6);
    std::puts("PASS: retained output bits, greedy IDs, bonus/accept cap and corruption control");
}
