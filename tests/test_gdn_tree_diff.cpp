// SPDX-License-Identifier: AGPL-3.0-only
// Equation 3 -- low-rank differential GDN tree perturbation: the CPU oracle for ops/kernels/vj_vm_spec_ops.hip.
//
// For M = 1, 4, 8, 16 over chains and branching trees, at a = 0 (reject), a partial node and a = M:
//   * Mode B (parity) commits the accepted path at 0 ULP: the committed state and the accepted node's output
//     are memcmp-identical to the sequential FP32 chain over that path;
//   * Mode A (differential) stays inside 1e-6 of the same chain, state and output;
//   * the verify pass writes no byte of S_0 and no byte of the frozen conv ring C_0, and its per-node outputs
//     agree with the chain over each node's own path inside 1e-6;
//   * a == 0 writes nothing at all (0-byte no-op in both modes).
// Negative controls: the FP32 tape replays the chain exactly after the committed state is destroyed, while an
// FP16-narrowed tape does not (whole tape for Mode B, u_tilde alone for Mode A) -- which is why it stays FP32.
// Plus the Gamma law: exp(ell_m - ell_j) stays correct where exp(ell_m) / exp(ell_j) is 0/0 or silently 0.
#include "ops/kernels/vj_vm_spec_ops_ref.hpp"
#include "core/fp_oracles.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace vegajet;
using namespace vegajet::vmspec;

uint32_t g_pass = 0;
uint32_t g_fail = 0;

void expect(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL %s\n", what);
    }
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

// Index of the first element whose bits differ, or the element count when the two planes are identical.
size_t first_diff(const std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return i;
    return a.size();
}

// Parent table shapes. pa[m] in [0, m-1] with pa[m] == 0 meaning "attaches to the frozen root S_0".
int32_t pa_chain(uint32_t m) { return static_cast<int32_t>(m) - 1; }
int32_t pa_binary(uint32_t m) { return static_cast<int32_t>(m / 2u); }
int32_t pa_star(uint32_t m) { return (m <= 2u) ? 0 : 1; }
int32_t pa_mixed(uint32_t m) { return static_cast<int32_t>((m * 5u + 3u) % m); }

// One GDN tree layer: every plane the plan's descriptors point at, the topology and the tape.
struct Fixture {
    uint32_t M, nk, nv, dk, dv, conv_dim, stride_in;
    static constexpr uint32_t K = 4u;
    std::vector<int32_t> pa;      // [M+1]
    std::vector<float> conv_w;    // [conv_dim][K]
    std::vector<float> raw;       // [M+1][stride_in]
    std::vector<float> ring_in;   // 3 x conv_dim, oldest first
    std::vector<float> ring_out;  // 3 x conv_dim
    std::vector<float> alpha, beta, dt_bias, ssm_a;
    std::vector<float> state;     // [nv][dv][dk]
    std::vector<float> conv;      // [M+1][conv_dim]
    std::vector<float> tape;
    std::vector<float> rec;       // [M+1][nv][dv]
    std::vector<float> out;       // [nv][dv]
    vm::GdnDesc gdn{};
    vm::VjVmTreeDesc tree{};
    VjGdnTreePlan plan{};

    Fixture(uint32_t nodes, uint32_t nk_, uint32_t nv_, uint32_t dk_, uint32_t dv_, int32_t (*pa_fn)(uint32_t),
            uint64_t seed)
        : M(nodes), nk(nk_), nv(nv_), dk(dk_), dv(dv_), conv_dim(2u * nk_ * dk_ + nv_ * dv_), stride_in(conv_dim) {
        VJ_CHECK(dk % kLaneGroups == 0u && dk <= kMaxGdnDim && dv <= kMaxGdnDim && M >= 1u && M <= kMaxNodes);
        pa.assign(M + 1u, 0);
        for (uint32_t m = 1; m <= M; ++m) pa[m] = pa_fn(m);
        conv_w.resize(size_t(conv_dim) * K);
        raw.assign(size_t(M + 1u) * stride_in, 0.0f);
        ring_in.assign(size_t(kRingRows) * conv_dim, 0.0f);
        ring_out.assign(size_t(kRingRows) * conv_dim, 0.0f);
        alpha.assign(size_t(M + 1u) * nv, 0.0f);
        beta.assign(size_t(M + 1u) * nv, 0.0f);
        dt_bias.resize(nv);
        ssm_a.resize(nv);
        state.resize(size_t(nv) * dv * dk);
        conv.assign(size_t(M + 1u) * conv_dim, 0.0f);
        tape.assign(size_t(tape_floats(nv, M, dk, dv)), 0.0f);
        rec.assign(size_t(M + 1u) * nv * dv, 0.0f);
        out.assign(size_t(nv) * dv, 0.0f);

        std::mt19937_64 gen(seed);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        // Raw projections: every (node, head) slice is unit norm, so the four-tap conv keeps the recurrence in
        // the magnitude range GDN is defined for. The separate L2-norm kernel that production runs after the
        // conv is untouched by this equation and is not modelled here.
        for (uint32_t m = 1; m <= M; ++m) {
            for (uint32_t p = 0; p < 2u * nk + nv; ++p) {
                float* row = raw.data() + size_t(m) * stride_in + size_t(p) * dk;
                double sq = 0.0;
                for (uint32_t i = 0; i < dk; ++i) {
                    row[i] = gauss(gen);
                    sq += double(row[i]) * double(row[i]);
                }
                const float inv = float(1.0 / std::sqrt(sq));
                for (uint32_t i = 0; i < dk; ++i) row[i] *= inv;
            }
        }
        for (float& x : ring_in) x = 0.5f * gauss(gen);
        for (float& w : conv_w) w = 0.5f * gauss(gen);
        for (uint32_t h = 0; h < nv; ++h) {
            dt_bias[h] = unit(gen) - 0.5f;
            ssm_a[h] = -std::exp((unit(gen) - 0.75f) * 2.0f);   // GDN: a = -exp(A_log) < 0
        }
        for (uint32_t m = 1; m <= M; ++m) {
            for (uint32_t h = 0; h < nv; ++h) {
                alpha[size_t(m) * nv + h] = 2.0f * unit(gen) - 1.0f;
                beta[size_t(m) * nv + h] = 4.0f * unit(gen) - 2.0f;
            }
        }
        for (float& s : state) s = 0.1f * gauss(gen);

        gdn.conv = reinterpret_cast<uint64_t>(conv.data());
        gdn.alpha = reinterpret_cast<uint64_t>(alpha.data());
        gdn.beta = reinterpret_cast<uint64_t>(beta.data());
        gdn.dt_bias = reinterpret_cast<uint64_t>(dt_bias.data());
        gdn.a = reinterpret_cast<uint64_t>(ssm_a.data());
        gdn.state = reinterpret_cast<uint64_t>(state.data());
        gdn.out = reinterpret_cast<uint64_t>(out.data());
        gdn.nk = nk;
        gdn.nv = nv;
        gdn.dk = dk;
        gdn.dv = dv;
        gdn.eps = 0.0f;
        gdn.gdn_rollback_slot = 0;

        tree.tree_pa_ptr = reinterpret_cast<uint64_t>(pa.data());
        tree.gdn_tape_ptr = reinterpret_cast<uint64_t>(tape.data());
        tree.batch_tokens = M;
        tree.split_k_parts = 1;
        tree.row_global_offset = 0;
        tree.commit_node_a = 0;
        tree.commit_mode = 0;
        tree.reserved = 0;

        plan.gdn = reinterpret_cast<uint64_t>(&gdn);
        plan.tree = reinterpret_cast<uint64_t>(&tree);
        plan.conv_w = reinterpret_cast<uint64_t>(conv_w.data());
        plan.raw_in = reinterpret_cast<uint64_t>(raw.data());
        plan.ring_in = reinterpret_cast<uint64_t>(ring_in.data());
        plan.ring_out = reinterpret_cast<uint64_t>(ring_out.data());
        plan.rec_out = reinterpret_cast<uint64_t>(rec.data());
        plan.stride_in = stride_in;
        plan.conv_dim = conv_dim;
        plan.conv_k = K;
        plan.reserved = 0;
    }
};

struct Case {
    const char* name;
    int32_t (*pa_fn)(uint32_t);
};

// Mode A / Mode B parity for one (shape, tree, a) combination.
void run_combination(uint32_t nodes, const Case& cs, uint32_t a, uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv,
                     uint64_t seed) {
    Fixture f(nodes, nk, nv, dk, dv, cs.pa_fn, seed);
    expect(vm::tree_desc_ok(f.tree), "fixture descriptor is legal");
    const std::vector<float> s0 = f.state;
    const std::vector<float> ring0 = f.ring_in;   // the frozen pre-history C_0, exactly as the verifier sees it
    const std::vector<float> ring_start = f.ring_out;   // zeroed: nothing has committed yet

    tree_conv_ref(f.plan);
    tree_verify_ref(f.plan);
    expect(std::memcmp(f.state.data(), s0.data(), s0.size() * sizeof(float)) == 0,
           "verify wrote no byte of S_0");
    expect(std::memcmp(f.ring_in.data(), ring0.data(), ring0.size() * sizeof(float)) == 0,
           "verify wrote no byte of the frozen conv ring C_0");

    // Independent sequential oracle over the accepted path: state and accepted-node output.
    std::vector<float> chain_state(s0.size(), 0.0f), chain_out(f.out.size(), 0.0f);
    f.state = s0;
    tree_chain_ref(f.plan, a, chain_state.data(), chain_out.data());

    // Mode B (parity): 0 ULP, so memcmp of the state and of the accepted node's output.
    f.state = s0;
    f.tree.commit_node_a = a;
    f.tree.commit_mode = 0;
    tree_commit_ref(f.plan);
    const std::vector<float> zeros(f.out.size(), 0.0f);
    if (a == 0u) {
        expect(std::memcmp(f.state.data(), s0.data(), s0.size() * sizeof(float)) == 0,
               "Mode B a == 0 wrote no byte of S");
        expect(std::memcmp(f.out.data(), zeros.data(), f.out.size() * sizeof(float)) == 0,
               "Mode B a == 0 wrote no byte of out");
    } else {
        expect(first_diff(f.state, chain_state) == f.state.size(),
               "Mode B state is bit-identical to the sequential chain");
        expect(std::memcmp(f.out.data(), chain_out.data(), f.out.size() * sizeof(float)) == 0,
               "Mode B accepted-node output is bit-identical to the sequential chain");
    }

    // Mode A (differential): < 1e-6 from the same chain.
    f.state = s0;
    f.tree.commit_mode = 1;
    tree_commit_ref(f.plan);
    double ds = 0.0, dov = 0.0;
    if (a == 0u) {
        expect(std::memcmp(f.state.data(), s0.data(), s0.size() * sizeof(float)) == 0,
               "Mode A a == 0 wrote no byte of S");
        std::printf("  M=%2u %-6s a= 0  reject: 0-byte no-op | Mode B memcmp=0, Mode A memcmp=0\n", nodes, cs.name);
    } else {
        ds = max_abs_diff(f.state, chain_state);
        dov = max_abs_diff(f.out, chain_out);
        expect(ds < 1e-6, "Mode A state within 1e-6 of the sequential chain");
        expect(dov < 1e-6, "Mode A accepted-node output within 1e-6 of the sequential chain");
    }

    // The conv ring only moves on a real commit, and it moves to the accepted path's newest raw projections.
    int ring_bad = 0;
    if (a == 0u) {
        ring_bad = std::memcmp(f.ring_out.data(), ring_start.data(), ring_start.size() * sizeof(float)) == 0
                       ? 0
                       : 1;
        expect(ring_bad == 0, "a == 0 left the conv ring C_0 byte-identical");
    } else {
        const uint32_t cd = f.conv_dim;
        const int32_t p1 = f.pa[a];
        for (uint32_t ch = 0; ch < cd; ++ch) {
            ring_bad += f.ring_out[2ull * cd + ch] != f.raw[size_t(a) * f.stride_in + ch];
            ring_bad += f.ring_out[cd + ch] !=
                        ((p1 != 0) ? f.raw[size_t(p1) * f.stride_in + ch] : ring0[2ull * cd + ch]);
            ring_bad += f.ring_out[ch] != ((p1 != 0 && f.pa[p1] != 0) ? f.raw[size_t(f.pa[p1]) * f.stride_in + ch]
                                                                    : ring0[cd + ch]);
        }
        expect(ring_bad == 0, "the committed conv ring is the accepted path's three newest raw projections");
        if (std::strcmp(cs.name, "chain") == 0 && a >= 3u) {
            // On a chain the three newest tokens are nodes a - 2, a - 1, a, so the ring can be checked against
            // the raw rows directly instead of through the parent walk above.
            int bad = 0;
            for (uint32_t ch = 0; ch < cd; ++ch) {
                bad += f.ring_out[ch] != f.raw[size_t(a - 2u) * f.stride_in + ch];
                bad += f.ring_out[cd + ch] != f.raw[size_t(a - 1u) * f.stride_in + ch];
                bad += f.ring_out[2ull * cd + ch] != f.raw[size_t(a) * f.stride_in + ch];
            }
            expect(bad == 0, "a chain commit leaves the last three raw rows in the ring, oldest first");
        }
    }

    // The verify pass's per-node outputs: node m must land on the chain over m's own path.
    double worst = 0.0;
    f.state = s0;
    for (uint32_t m = 1; m <= nodes; ++m) {
        std::vector<float> s(s0.size(), 0.0f), o(f.out.size(), 0.0f);
        tree_chain_ref(f.plan, m, s.data(), o.data());
        for (uint32_t h = 0; h < nv; ++h)
            for (uint32_t j = 0; j < dv; ++j)
                worst = std::max(worst, std::fabs(double(f.rec[(size_t(m) * nv + h) * dv + j]) -
                                                  double(o[size_t(h) * dv + j])));
    }
    expect(worst < 1e-6, "verify per-node outputs within 1e-6 of each node's chain");
    if (a != 0u) {
        std::printf("  M=%2u %-6s a=%2u  Mode B state/out memcmp=0 | Mode A max|dS|=%.3e max|dO|=%.3e"
                    " | verify nodes max|dO|=%.3e\n",
                    nodes, cs.name, a, ds, dov, worst);
    }
}

// The FP32 tape is what preserves exact rollback; a narrowed (FP16) tape does not.
void run_tape_control(uint32_t nv, uint32_t dk, uint32_t dv, uint64_t seed) {
    const uint32_t nodes = vm::kMaxTreeTokens;
    Fixture f(nodes, 2u, nv, dk, dv, pa_binary, seed);
    const std::vector<float> s0 = f.state;
    tree_conv_ref(f.plan);
    tree_verify_ref(f.plan);
    std::vector<float> chain(s0.size(), 0.0f), chain_out(f.out.size(), 0.0f);
    tree_chain_ref(f.plan, nodes, chain.data(), chain_out.data());
    const std::vector<float> tape_fp32 = f.tape;
    const std::vector<float> poison(s0.size(), 1234.5f);

    f.tree.commit_node_a = nodes;
    f.tree.commit_mode = 0;
    f.state = s0;
    tree_commit_ref(f.plan);
    expect(first_diff(f.state, chain) == f.state.size(), "Mode B FP32 tape commit equals the chain");

    // Destroy the committed state down to garbage; S_0 is the only other legal input to a commit.
    f.state = poison;
    expect(first_diff(f.state, chain) != f.state.size(), "the poison really differs from the chain");
    f.state = s0;
    tree_commit_ref(f.plan);
    expect(first_diff(f.state, chain) == f.state.size(),
           "Mode B replay from the FP32 tape recovers the identical chain");

    // FP16-narrowed tape: every field rounded to FP16, which is what narrowing the tape would ship.
    auto narrow = [](float x) { return oracles::f16_to_f32(oracles::f32_to_f16(x)); };
    f.tape = tape_fp32;
    for (float& x : f.tape) x = narrow(x);
    f.state = s0;
    tree_commit_ref(f.plan);
    const size_t at16 = first_diff(f.state, chain);
    const double d16 = max_abs_diff(f.state, chain);
    expect(at16 != f.state.size(), "FP16 tape does NOT reproduce the chain (negative control)");
    std::printf("  FP16 tape (Mode B): first state diff at %zu, max|dS| = %.3e -- the tape must stay FP32\n", at16,
                d16);

    // u_tilde alone narrowed breaks the Mode A 1e-6 budget with k, v, alpha, beta and ell left intact.
    f.tape = tape_fp32;
    for (uint32_t h = 0; h < nv; ++h)
        for (uint32_t m = 1; m <= nodes; ++m) {
            float* r = f.tape.data() + size_t(h) * (nodes + 1u) * tape_record_floats(dk, dv) +
                       size_t(m) * tape_record_floats(dk, dv);
            for (uint32_t j = 0; j < dv; ++j) r[tape_u_off(dk, dv) + j] = narrow(r[tape_u_off(dk, dv) + j]);
        }
    f.state = s0;
    f.tree.commit_mode = 1;
    tree_commit_ref(f.plan);
    const double du = max_abs_diff(f.state, chain);
    expect(!(du < 1e-6), "FP16 u_tilde breaks the Mode A 1e-6 budget (negative control)");
    std::printf("  FP16 u_tilde (Mode A): max|dS| = %.3e, outside the 1e-6 budget\n", du);
}

// exp(ell_m - ell_j) survives a log-decay span where exp(ell) itself is already 0 or denormal.
void run_gamma_law() {
    // Every span below has exp(ell_m) underflowing: alone, the two factors are 0 (or 0/0), so the quotient the
    // law forbids is silently 0 or NaN while the difference is an ordinary number.
    const float spans[][2] = {{-80.0f, -160.0f}, {-110.0f, -110.5f}, {-200.0f, -200.5f}, {-300.0f, -301.0f}};
    for (const auto& sp : spans) {
        const float ell_j = sp[0], ell_m = sp[1];
        const float got = gdn_gamma(ell_m, ell_j);
        const float want = std::exp(ell_m - ell_j);
        expect(std::memcmp(&got, &want, sizeof(float)) == 0, "Gamma is exp of the difference");
        expect(got > 0.0f && got <= 1.0f, "Gamma is in (0, 1]");
        const float naive = std::exp(ell_m) / std::exp(ell_j);
        const bool naive_bad =
            !std::isfinite(naive) || std::fabs(double(naive) - double(want)) > 1e-6 * double(want);
        expect(naive_bad, "exp(ell_m) / exp(ell_j) is wrong over the same span (why the law exists)");
        std::printf("  ell_j=%-7.1f ell_m=%-7.1f exp(ell_m-ell_j)=%.6e  exp(ell_m)/exp(ell_j)=%.6g%s\n", ell_j, ell_m,
                    double(got), double(naive), std::isfinite(naive) ? "" : " (not finite)");
    }
    // Every Gamma of a real tree path is in (0, 1] and ell never increases along a path.
    Fixture f(8u, 2u, 2u, 64u, 64u, pa_binary, 0x6a09e667f3bcc909ull);
    tree_conv_ref(f.plan);
    tree_verify_ref(f.plan);
    bool range_ok = true, monotone_ok = true;
    for (uint32_t h = 0; h < f.nv; ++h) {
        const float* tape = f.tape.data() + size_t(h) * (f.M + 1u) * tape_record_floats(f.dk, f.dv);
        float ell[kMaxNodes + 1u];
        ell[0] = 0.0f;
        for (uint32_t m = 1; m <= f.M; ++m) {
            const float ell_m = tape[size_t(m) * tape_record_floats(f.dk, f.dv) + kTapeEll];
            const float ell_p = ell[f.pa[m]];
            ell[m] = ell_m;
            if (!(ell_m <= 0.0f) || !(ell_m <= ell_p)) monotone_ok = false;
            const uint32_t dep = tree_depth(f.pa.data(), m);
            for (uint32_t lag = 1; lag <= dep; ++lag) {
                const float g = gdn_gamma(ell_m, ell[tree_ancestor(f.pa.data(), m, lag)]);
                if (!(g > 0.0f) || !(g <= 1.0f)) range_ok = false;
            }
        }
    }
    expect(monotone_ok, "path log-decays are non-positive and non-increasing");
    expect(range_ok, "every path Gamma of a real tree is in (0, 1]");
}

}  // namespace

int main() {
    const Case trees[] = {{"chain", pa_chain}, {"binary", pa_binary}, {"star", pa_star}, {"mixed", pa_mixed}};
    const uint32_t widths[] = {1u, 4u, 8u, 16u};
    uint32_t combos = 0;
    for (uint32_t nodes : widths) {
        for (const Case& cs : trees) {
            const uint32_t accepts[] = {0u, nodes > 1u ? nodes / 2u : 1u, nodes};
            for (uint32_t i = 0; i < 3u; ++i) {
                if (i == 2u && accepts[2] == accepts[1]) continue;   // M = 1: the partial node is the full path
                run_combination(nodes, cs, accepts[i], 2u, 2u, 64u, 64u,
                                0x1234567ull + 977ull * nodes + uint64_t(accepts[i]));
                ++combos;
            }
        }
    }
    std::printf("-- %u (M, tree, a) combinations on dk = dv = 64, nk = nv = 2 --\n", combos);

    // Canonical GDN key/value width (dk = dv = 128, the production layer) with the full tree. nk = nv = 8 keeps
    // this case inside the oracle's budget while pinning the 128-row slicing and the full M.
    run_combination(16u, trees[0], 16u, 8u, 8u, 128u, 128u, 0xcafebabedeadbeefull);

    run_gamma_law();
    run_tape_control(2u, 64u, 64u, 0xfeedfacecafebeefull);

    std::printf("\n%d passed, %d failed\n", int(g_pass), int(g_fail));
    return g_fail == 0 ? 0 : 1;
}
