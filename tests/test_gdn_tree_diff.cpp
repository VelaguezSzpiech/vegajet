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
// And, printed as the "EQ3 NUMERICS REPORT" block, the measurement of what a commit kernel that reduces the key
// dimension in a different canonical order (64-lane Split-V instead of the contract's 16 slices) costs: order A
// vs order B on one dot product, and the resulting state / accepted-node output / projected-logit spread against
// the unmodified chain oracle, which is also why Mode B's 0 ULP depends on both sides sharing one order.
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

// Offset of conv-ring channel `ch`, slot 0 = oldest .. kRingRows-1 = newest. The ring is channel-major,
// ring[ch * kRingRows + slot] (vj_vm_spec_ops_ref.hpp: "CONV-DIM MAJOR ... the channel stride is kRingRows"),
// written by the commit and read by the conv pre-pass, so the expectation below must use the same offsets.
size_t ring_ix(uint32_t ch, uint32_t slot) { return static_cast<size_t>(ch) * kRingRows + slot; }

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
        plan.conv_tree = reinterpret_cast<uint64_t>(conv.data());  // the tree's own normalised plane
        plan.rec_out = reinterpret_cast<uint64_t>(rec.data());
        plan.stride_in = stride_in;
        plan.conv_dim = conv_dim;
        plan.conv_k = K;
        // The plan is aggregate-initialised above, so every remaining field (the header's `reserved`, or the
        // `node_bias` / `flags` pair that replaces it) keeps its zero-initialised value: node-indexed planes,
        // already-normalised conv rows.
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
            ring_bad += f.ring_out[ring_ix(ch, 2u)] != f.raw[size_t(a) * f.stride_in + ch];
            ring_bad += f.ring_out[ring_ix(ch, 1u)] !=
                        ((p1 != 0) ? f.raw[size_t(p1) * f.stride_in + ch] : ring0[ring_ix(ch, 2u)]);
            ring_bad += f.ring_out[ring_ix(ch, 0u)] != ((p1 != 0 && f.pa[p1] != 0)
                                                           ? f.raw[size_t(f.pa[p1]) * f.stride_in + ch]
                                                           : ring0[ring_ix(ch, 1u)]);
        }
        expect(ring_bad == 0, "the committed conv ring is the accepted path's three newest raw projections");
        if (std::strcmp(cs.name, "chain") == 0 && a >= 3u) {
            // On a chain the three newest tokens are nodes a - 2, a - 1, a, so the ring can be checked against
            // the raw rows directly instead of through the parent walk above.
            int bad = 0;
            for (uint32_t ch = 0; ch < cd; ++ch) {
                bad += f.ring_out[ring_ix(ch, 0u)] != f.raw[size_t(a - 2u) * f.stride_in + ch];
                bad += f.ring_out[ring_ix(ch, 1u)] != f.raw[size_t(a - 1u) * f.stride_in + ch];
                bad += f.ring_out[ring_ix(ch, 2u)] != f.raw[size_t(a) * f.stride_in + ch];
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

// ============================================================================================================
// EQ3 numerics measurement: what a *different* key-reduction order costs Equation 3.
//
// This block measures only. It does not touch the parity contract above and it relaxes nothing: every existing
// assertion stays exactly as it is, and the assertions added at the end are bounds the measured numbers justify
// (plus the harness control that this local replay really is the reference commit).
//
// Why it matters: the contract's canonical order is order A (vmspec::gdn_col_dot). Mode B reaches 0 ULP
// *because* the verify, the Mode B commit replay and the sequential chain all reduce in that one order. A commit
// kernel that reduces some other way -- order B, the 64-lane Split-V shape the conv path already uses -- is
// numerically a different function, and this block quantifies by how much.
// ============================================================================================================

constexpr uint32_t kSplitVLanes = 64u;

// Order A: the contract's canonical order, 16 contiguous slices of dk/16 summed left to right and combined by
// the XOR butterfly over the 16 lane groups. Kept as a one-line wrapper so both orders read as peers here.
float dot_order_a(const float* s, const float* k, uint32_t dk) { return gdn_col_dot(s, k, dk); }

// Order B: 64-lane Split-V. Lane l accumulates the rows it owns (l, l + 64) left to right, then the 64 lane
// partials are combined by a pairwise halving tree. At dk = 128 every lane owns exactly two rows.
float dot_order_b(const float* s, const float* k, uint32_t dk) {
    const uint32_t rows = dk / kSplitVLanes;
    float p[kSplitVLanes];
    for (uint32_t l = 0; l < kSplitVLanes; ++l) {
        float acc = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) acc = fmaf(s[l + r * kSplitVLanes], k[l + r * kSplitVLanes], acc);
        p[l] = acc;
    }
    for (uint32_t stride = kSplitVLanes / 2u; stride != 0u; stride >>= 1u)
        for (uint32_t l = 0; l < stride; ++l) p[l] = p[l] + p[l + stride];
    return p[0];
}

// Ordered ULP distance of two floats with the same sign (the only case these reductions produce).
uint32_t ulp_diff(float a, float b) {
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof ia);
    std::memcpy(&ib, &b, sizeof ib);
    const long long x = (ia < 0) ? (0x80000000LL - static_cast<long long>(ia)) : static_cast<long long>(ia);
    const long long y = (ib < 0) ? (0x80000000LL - static_cast<long long>(ib)) : static_cast<long long>(ib);
    return static_cast<uint32_t>(x > y ? x - y : y - x);
}

double max_abs_val(const std::vector<float>& v) {
    double m = 0.0;
    for (float x : v) m = std::max(m, std::fabs(double(x)));
    return m;
}

// Measured A-vs-B disagreement of one dot product over `trials` random FP32 draws.
struct DotSpread {
    double max_abs;
    double max_rel;        // max |dA - dB| / |dA| -- cancellation inflates this, so it is not a bound on its own
    double max_rel_scale;  // max |dA - dB| / sum |s_i k_i| -- cancellation-free: the conditioning of the sum
    uint32_t max_ulp;
    uint32_t nonzero;   // draws whose two results are not the same bits
};

DotSpread measure_order_spread(uint32_t dk, uint32_t trials, uint64_t seed, bool gdn_like) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> s(dk), k(dk);
    DotSpread r{0.0, 0.0, 0.0, 0u, 0u};
    for (uint32_t t = 0; t < trials; ++t) {
        for (uint32_t i = 0; i < dk; ++i) {
            s[i] = gauss(gen);
            k[i] = gauss(gen);
        }
        if (gdn_like) {
            // The magnitudes Equation 3 actually sees: k is a conv row the pre-pass already L2-normalised,
            // s is a state column of the GDN recurrence (entries of order 0.1).
            double sq = 0.0;
            for (float x : k) sq += double(x) * double(x);
            const float inv = float(1.0 / std::sqrt(sq));
            for (float& x : k) x *= inv;
            for (float& x : s) x *= 0.1f;
        }
        double scale = 0.0;
        for (uint32_t i = 0; i < dk; ++i) scale += std::fabs(double(s[i]) * double(k[i]));
        const float a = dot_order_a(s.data(), k.data(), dk);
        const float b = dot_order_b(s.data(), k.data(), dk);
        const double d = std::fabs(double(a) - double(b));
        r.max_abs = std::max(r.max_abs, d);
        if (a != 0.0f) r.max_rel = std::max(r.max_rel, d / std::fabs(double(a)));
        if (scale > 0.0) r.max_rel_scale = std::max(r.max_rel_scale, d / scale);
        r.max_ulp = std::max(r.max_ulp, ulp_diff(a, b));
        if (std::memcmp(&a, &b, sizeof a) != 0) ++r.nonzero;
    }
    return r;
}

// One chronological chain step with a selectable reduction order inside the prediction dot. Algebraically
// identical to vmspec::gdn_col_step, which is this with order A.
void col_step_with(float* s, const float* k, float v, float g, float b, uint32_t dk,
                   float (*dot)(const float*, const float*, uint32_t)) {
    for (uint32_t i = 0; i < dk; ++i) s[i] = s[i] * g;
    const float pred = dot(s, k, dk);
    const float delta = b * (v - pred);
    for (uint32_t i = 0; i < dk; ++i) s[i] = s[i] + k[i] * delta;
}

// Mode B (parity) commit replay of accepted node a, structurally the mode-0 branch of vmspec::tree_commit_ref:
// it reads only the FP32 tape (alpha, beta, k, v) and S_0. It writes to caller buffers so the fixture's S_0 and
// the header's own commit stay untouched. With order A this must be bit-identical to tree_commit_ref -- that is
// the harness control asserted below, so a non-zero difference can only come from the reduction order.
void commit_mode_b_with(const VjGdnTreePlan& plan, uint32_t a,
                        float (*dot)(const float*, const float*, uint32_t), float* state_out, float* out) {
    const vm::GdnDesc& d = *plan_gdn(plan);
    const vm::VjVmTreeDesc& t = *plan_tree(plan);
    const int32_t* pa = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(t.tree_pa_ptr));
    const float* tape = plan_floats(t.gdn_tape_ptr);
    const float* conv = plan_floats(d.conv);
    const float* dt = plan_floats(d.dt_bias);
    const float* ssm = plan_floats(d.a);
    const float* s0 = plan_floats(d.state);
    const uint32_t M = t.batch_tokens, nk = d.nk, nv = d.nv, dk = d.dk, dv = d.dv;
    uint32_t path[kMaxNodes];
    const uint32_t np = tree_path(pa, a, path);
    for (uint32_t h = 0; h < nv; ++h) {
        const uint32_t hk = h % nk;
        const float* base = tape + static_cast<uint64_t>(h) * (M + 1u) * tape_record_floats(dk, dv);
        const float* qa = conv + static_cast<uint64_t>(a) * plan.conv_dim + static_cast<uint64_t>(hk) * dk;
        float s[kMaxGdnDim];
        for (uint32_t j = 0; j < dv; ++j) {
            for (uint32_t i = 0; i < dk; ++i) s[i] = s0[(static_cast<uint64_t>(h) * dv + j) * dk + i];
            for (uint32_t e = 0; e < np; ++e) {
                const float* r = base + static_cast<uint64_t>(path[e]) * tape_record_floats(dk, dv);
                col_step_with(s, r + tape_k_off(), r[tape_v_off(dk) + j],
                              gdn_decay(r[kTapeAlpha], dt[h], ssm[h]), r[kTapeBeta], dk, dot);
            }
            for (uint32_t i = 0; i < dk; ++i) state_out[(static_cast<uint64_t>(h) * dv + j) * dk + i] = s[i];
            if (out) out[static_cast<uint64_t>(h) * dv + j] = dot(s, qa, dk);
        }
    }
}

// The EQ3 consequence: M = 8 chain tokens at production width, chain oracle (order A, unmodified) against the
// reference verify tape replayed by a Mode B commit kernel that reduces in order B, then a dummy 2048-wide
// fp32 logit head over the accepted node's output of every node 1..M.
void run_eq3_numerics() {
    const uint32_t M = 8u, nk = 8u, nv = 32u, dk = kMaxGdnDim, dv = kMaxGdnDim;
    const uint32_t trials = 2000u;

    // (1) The two canonical reduction orders on the same dot product, dk = 128.
    const DotSpread generic = measure_order_spread(dk, trials, 0x0123456789abcdefull, false);
    const DotSpread gdnlike = measure_order_spread(dk, trials, 0xfedcba9876543210ull, true);

    // (2)(iii) Dummy 2048-wide logit head over the accepted node's output [nv][dv] of every node 1..M. One fixed
    // FP32 projection is used for both sides, so the projected logits differ only through the state/output.
    const uint32_t vocab = 2048u;
    const size_t fan = size_t(nv) * dv;
    std::vector<float> W(size_t(vocab) * fan);
    {
        std::mt19937_64 wgen(0x2048ull);
        std::normal_distribution<float> wgauss(0.0f, 1.0f);
        const float wscale = float(1.0 / std::sqrt(double(fan)));
        for (float& w : W) w = wgauss(wgen) * wscale;
    }
    std::vector<float> la(vocab), lb(vocab);
    auto logits_of = [&](const std::vector<float>& o, std::vector<float>& lg) {
        for (uint32_t t = 0; t < vocab; ++t) {
            const float* w = W.data() + size_t(t) * fan;
            float acc = 0.0f;
            for (size_t i = 0; i < fan; ++i) acc = fmaf(w[i], o[i], acc);
            lg[t] = acc;
        }
    };

    // Repeated over independent chain draws, so the report is a worst case and not one lucky tree.
    const uint64_t seeds[] = {0x5eed0f3a11c0ffeeull, 0x1d0c4e5a7b9f3210ull, 0xa5a5deadbeef1234ull,
                              0x0badc0de5eed5678ull};
    const uint32_t nseeds = sizeof(seeds) / sizeof(seeds[0]);
    double worst_rel_s = 0.0, worst_ds = 0.0, worst_max_s = 0.0;
    double worst_dO = 0.0, worst_o = 0.0, worst_dlogit = 0.0;
    uint32_t flips = 0u, nodes_total = 0u, logit_diff = 0u, logit_total = 0u, out_diff = 0u, out_total = 0u;
    std::vector<double> seed_rel(nseeds, 0.0);

    for (uint32_t si = 0; si < nseeds; ++si) {
        Fixture fs(M, nk, nv, dk, dv, pa_chain, seeds[si]);
        const std::vector<float> fs0 = fs.state;
        tree_conv_ref(fs.plan);
        tree_verify_ref(fs.plan);

        // (i) The unmodified sequential chain oracle over the whole M-token path.
        std::vector<float> chain_state(fs0.size(), 0.0f), chain_out(fs.out.size(), 0.0f);
        tree_chain_ref(fs.plan, M, chain_state.data(), chain_out.data());

        // (ii) Reference verify tape + Mode B replay. Order A is the control: it must reproduce the chain bit for
        // bit, and it must reproduce the header's own commit, so an order-B difference below can only be the
        // reduction order and not something else in this harness.
        std::vector<float> a_state(fs0.size(), 0.0f), a_out(fs.out.size(), 0.0f);
        commit_mode_b_with(fs.plan, M, dot_order_a, a_state.data(), a_out.data());
        expect(first_diff(a_state, chain_state) == a_state.size() &&
                   std::memcmp(a_out.data(), chain_out.data(), a_out.size() * sizeof(float)) == 0,
               "EQ3 control: order-A Mode B replay is bit-identical to the sequential chain");
        fs.tree.commit_node_a = M;
        fs.tree.commit_mode = 0;
        fs.state = fs0;
        tree_commit_ref(fs.plan);
        expect(first_diff(fs.state, a_state) == fs.state.size(),
               "EQ3 control: the local Mode B replay equals vmspec::tree_commit_ref");
        fs.state = fs0;

        // (ii') The same replay, by a commit kernel that reduces in order B.
        std::vector<float> b_state(fs0.size(), 0.0f), b_out(fs.out.size(), 0.0f);
        commit_mode_b_with(fs.plan, M, dot_order_b, b_state.data(), b_out.data());
        const double max_s = max_abs_val(chain_state);
        const double ds = max_abs_diff(b_state, chain_state);
        seed_rel[si] = max_s > 0.0 ? ds / max_s : 0.0;
        worst_ds = std::max(worst_ds, ds);
        worst_max_s = std::max(worst_max_s, max_s);
        worst_rel_s = std::max(worst_rel_s, seed_rel[si]);

        // Every node of the chain taken as the accepted node: chain output against the order-B commit output,
        // projected through the dummy head and compared argmax by argmax.
        for (uint32_t a = 1; a <= M; ++a) {
            std::vector<float> ca_state(fs0.size(), 0.0f), ca_out(fs.out.size(), 0.0f);
            std::vector<float> cb_state(fs0.size(), 0.0f), cb_out(fs.out.size(), 0.0f);
            tree_chain_ref(fs.plan, a, ca_state.data(), ca_out.data());
            commit_mode_b_with(fs.plan, a, dot_order_b, cb_state.data(), cb_out.data());
            worst_dO = std::max(worst_dO, max_abs_diff(cb_out, ca_out));
            worst_o = std::max(worst_o, max_abs_val(ca_out));
            for (size_t i = 0; i < ca_out.size(); ++i)
                if (std::memcmp(&ca_out[i], &cb_out[i], sizeof(float)) != 0) ++out_diff;
            out_total += static_cast<uint32_t>(ca_out.size());
            logits_of(ca_out, la);
            logits_of(cb_out, lb);
            uint32_t am_a = 0, am_b = 0;
            for (uint32_t t = 1; t < vocab; ++t) {
                if (la[t] > la[am_a]) am_a = t;
                if (lb[t] > lb[am_b]) am_b = t;
            }
            if (am_a != am_b) ++flips;
            ++nodes_total;
            for (uint32_t t = 0; t < vocab; ++t) {
                const double d = std::fabs(double(la[t]) - double(lb[t]));
                if (d > 0.0) ++logit_diff;
                worst_dlogit = std::max(worst_dlogit, d);
            }
            logit_total += vocab;
        }
    }

    std::printf("\n== EQ3 NUMERICS REPORT ==\n");
    std::printf("  [1] key-reduction order A vs order B, dk = 128, %u random FP32 draws per regime\n", trials);
    std::printf("      A: 16 slices of dk/16 contiguous rows summed left to right, XOR butterfly over 16 lane groups\n");
    std::printf("      B: 64-lane Split-V, lane l takes rows l and l+64, then a 64-lane pairwise tree\n");
    std::printf("      generic N(0,1) x N(0,1):       max|dA-dB| = %.3e  max rel = %.3e  max ULP = %-5u differ %u/%u\n",
                generic.max_abs, generic.max_rel, generic.max_ulp, generic.nonzero, trials);
    std::printf("      GDN-like (unit-norm k, 0.1 s): max|dA-dB| = %.3e  max rel = %.3e  max ULP = %-5u differ %u/%u\n",
                gdnlike.max_abs, gdnlike.max_rel, gdnlike.max_ulp, gdnlike.nonzero, trials);
    std::printf("      cancellation-free max |dA-dB|/sum|s_i k_i|: generic %.3e, GDN-like %.3e\n",
                generic.max_rel_scale, gdnlike.max_rel_scale);
    std::printf("  [2] Eq3 consequence: chain M = %u, dk = dv = %u, nv = %u, nk = %u, %u independent draws\n", M, dk, nv,
                nk, nseeds);
    std::printf("      chain oracle reduces in A; the Mode B commit kernel replays the reference verify tape in B\n");
    std::printf("      control: order-A replay vs chain = memcmp 0 on state and accepted-node output, every draw\n");
    std::printf("      (i) chain state after %u tokens vs (ii) verify + Mode B commit:\n", M);
    std::printf("          max|dS| = %.3e  max|S| = %.3e  max|dS|/|S| = %.3e\n", worst_ds, worst_max_s, worst_rel_s);
    std::printf("          per draw:");
    for (uint32_t si = 0; si < nseeds; ++si) std::printf(" %.3e", seed_rel[si]);
    std::printf("\n");
    std::printf("      accepted node output, %u node outputs: max|dO| = %.3e  max|O| = %.3e  bits differ %u/%u\n",
                nodes_total, worst_dO, worst_o, out_diff, out_total);
    std::printf("      fp32 logit head (%u wide, fan-in %zu, fp32 fma accumulation on both sides):\n", vocab, fan);
    std::printf("          argmax changed for %u of %u node outputs\n", flips, nodes_total);
    std::printf("          %u of %u logits differ (|dlogit| > 0), max|dlogit| = %.3e\n", logit_diff, logit_total,
                worst_dlogit);
    std::printf("== end EQ3 NUMERICS REPORT ==\n\n");

    // Bounds the numbers above justify, each an order of magnitude above the measured worst case. The two orders
    // are distinct functions, so a commit kernel that picks an order other than the chain's cannot be a 0 ULP
    // rollback of it; and the disagreement is reduction rounding, not divergence -- far under the Mode A 1e-6
    // budget it would have to fall back on, and orders of magnitude above zero.
    expect(gdnlike.nonzero > 0u && generic.nonzero > 0u, "EQ3: the two reduction orders are distinct functions");
    expect(gdnlike.max_rel_scale < 1e-6 && generic.max_rel_scale < 1e-6,
           "EQ3: order A vs B stay inside 1e-6 of the sum's own scale on one dot product");
    expect(gdnlike.max_rel < 1e-3 && generic.max_rel < 1e-3,
           "EQ3: order A vs B stay inside 1e-3 relative even on cancelling dot products");
    expect(worst_rel_s > 0.0 && worst_rel_s < 1e-4,
           "EQ3: an order-mismatched commit is non-zero but under 1e-4 relative in the state");
    expect(worst_dlogit < 1e-5, "EQ3: the order-mismatched commit moves no logit by more than 1e-5");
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
    run_eq3_numerics();

    std::printf("\n%d passed, %d failed\n", int(g_pass), int(g_fail));
    return g_fail == 0 ? 0 : 1;
}
