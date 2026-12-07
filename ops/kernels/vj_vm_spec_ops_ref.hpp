// SPDX-License-Identifier: AGPL-3.0-only
// Equation 3 -- low-rank differential GDN tree perturbation: shared contract + host FP32 reference.
//
// This header is the single source of truth for everything the gfx906 kernels (ops/kernels/vj_vm_spec_ops.hip)
// and the CPU oracle (tests/test_gdn_tree_diff.cpp) must agree on bit for bit:
//   * the FP32 commit-tape layout,
//   * the launch plan (the geometry GdnDesc alone cannot carry),
//   * the tree scalar maths: path log-decays, the Gamma law, the per-row chain step and the canonical
//     key-dimension reduction,
//   * the host FP32 twin of every kernel loop (conv pre-pass, verify, commit, and the sequential oracle).
//
// Node ids. The verifier's candidates are nodes 1..M with VjVmTreeDesc::batch_tokens = M; node 0 is the frozen
// root S_0 (ell_0 = 0, no k/v of its own) and pa[m] == 0 means "node m attaches directly to S_0". Every plane
// below is node-indexed 0..M with record/row 0 unused, so a node id indexes it without a -1 bias.
//
// Zero-dep header: it compiles unchanged as host C++ (the tests) and inside the --genco device translation unit,
// where VJ_SPEC_HD makes the scalar helpers __host__ __device__ (the vj_vm_math.hpp pattern).
#pragma once

#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define VJ_SPEC_HD __host__ __device__ __forceinline__
#else
#include <cmath>
#define VJ_SPEC_HD inline
#endif

namespace vegajet {
namespace vmspec {

// ---- launch geometry ---------------------------------------------------------------------------------------
// 240 workgroups of 256 threads is the fully resident Vega 20 grid (60 CU x 4 workgroups) every GDN tree launch
// uses (kWgs / kThreads, and the kernels pin kThreads in __launch_bounds__); a layer whose column count fills
// fewer workgroups leaves the rest to retire, it must not shrink the grid because the VM submits one launch
// shape per verify. Each workgroup owns 16 value columns (4 waves x 4 columns)
// and each lane of a wave owns dk/16 key rows of one column, which is the only split that keeps the S_0 column in
// registers (8 VGPR at dk = 128) inside the 64 VGPR gate while covering 4096 state columns with 240 workgroups.
constexpr uint32_t kWgs = 240u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kLaneGroups = 16u;   // key-dim slices, and the width of the canonical reduction butterfly
constexpr uint32_t kColsPerWg = 16u;    // value columns per workgroup (4 waves x 4 columns)
constexpr uint32_t kMaxGdnDim = 128u;   // dk and dv cap of the tree kernels (GDN: 128, 128)
constexpr uint32_t kMaxNodes = vm::kMaxTreeTokens;              // nodes 1..M, plus the frozen root 0
constexpr uint32_t kNodePlane = kMaxNodes + 1u;                 // node-indexed planes are 0..M

// ---- causal conv pre-pass ----------------------------------------------------------------------------------
// The three pre-history taps of the root come from the frozen conv ring C_0, which is laid out exactly as the
// engine stores it (core/vm_engine.cpp gdn_conv_ring, written by vj_universal_vm.hip gdn_conv and
// vj_vm_batch_ops.hip): CONV-DIM MAJOR, [conv_dim][kRingRows], oldest first inside a channel. `ring[ch][k]`
// multiplies tap weight w[ch][k], so the row stride is 1 and the channel stride is kRingRows; a ring laid out
// [kRingRows][conv_dim] would read a neighbouring channel's history and silently corrupt every conv tap.
constexpr uint32_t kRingRows = 3u;
// conv_pre must be the silu of the same four-tap fma chain the sequential conv kernel builds; the tree pre-pass
// reuses vmmath::gdn_conv_channel so both sides share one definition of the channel arithmetic.

// ---- FP32 commit tape --------------------------------------------------------------------------------------
// One record per (v-head, node): record (h, m) holds
//     [alpha_m, beta_m, ell_m, 0] [k_m: dk] [v_m: dv] [u_tilde_m: dv]
//
// The tape is FP32 AND MUST STAY FP32. Mode B replays (k_j, v_j, alpha_j, beta_j) chronologically to reproduce
// the sequential chain at 0 ULP, and Mode A commits from u_tilde; narrowing any field to FP16 breaks rollback
// in both modes -- tests/test_gdn_tree_diff.cpp asserts the FP32 tape recovers the chain exactly and that an
// FP16-narrowed tape does not. k_m is per (kv-head, node) and therefore stored once per v-head: 4x redundant at
// nv = 32, nk = 8, which costs 4 KiB per node and removes every cross-head stride rule from the tape.
constexpr uint32_t kTapeScalars = 4u;   // alpha, beta, ell, padding (keeps k_m 16 B aligned)
constexpr uint32_t kTapeAlpha = 0u;
constexpr uint32_t kTapeBeta = 1u;
constexpr uint32_t kTapeEll = 2u;

VJ_SPEC_HD uint32_t tape_record_floats(uint32_t dk, uint32_t dv) { return kTapeScalars + dk + 2u * dv; }
VJ_SPEC_HD uint32_t tape_k_off() { return kTapeScalars; }
VJ_SPEC_HD uint32_t tape_v_off(uint32_t dk) { return kTapeScalars + dk; }
VJ_SPEC_HD uint32_t tape_u_off(uint32_t dk, uint32_t dv) { return kTapeScalars + dk + dv; }
VJ_SPEC_HD uint64_t tape_record_off(uint32_t h, uint32_t m, uint32_t M, uint32_t dk, uint32_t dv) {
    return (static_cast<uint64_t>(h) * (M + 1u) + m) * tape_record_floats(dk, dv);
}
// Trace size of a whole tape (floats): the binder allocates this for VjVmTreeDesc::gdn_tape_ptr.
inline uint64_t tape_floats(uint32_t nv, uint32_t M, uint32_t dk, uint32_t dv) {
    return static_cast<uint64_t>(nv) * (M + 1u) * tape_record_floats(dk, dv);
}

// ---- launch plan -------------------------------------------------------------------------------------------
// The frozen VjVmTreeDesc carries the topology, the tape and the commit decision; this plan carries the layer
// geometry that GdnDesc alone cannot (the conv taps, the M candidate rows and the two scratch planes). Pointers
// are 64-bit values so the struct layout is identical on the host and inside the code object.
//
// GdnDesc planes as these kernels read them, all node-indexed 0..M (row 0 unused):
//   conv     [M+1][conv_dim]  convolved (and already L2-normalised) [q | k | v] rows, written by conv_pre
//   alpha    [M+1][nv]        raw decay projection (softplus + ssm_a give the log-decay)
//   beta     [M+1][nv]        raw beta projection (sigmoid gives the write strength)
//   dt_bias  [nv]  a  [nv]    per v-head decay bias and ssm_a, exactly as vmmath::gdn_column uses them
//   state    [nv][dv][dk]     the frozen root S_0 on entry, S_a after a commit (in place, one read one write)
//   out      [nv][dv]         output of the accepted node a (what the gated norm / quantiser consumes next)
struct alignas(8) VjGdnTreePlan {
    uint64_t gdn;       // const GdnDesc*
    uint64_t tree;      // const VjVmTreeDesc*
    uint64_t conv_w;    // const float* [conv_dim][K] causal conv taps
    uint64_t raw_in;    // const float* [M+1][stride_in] raw projections of the M candidates (conv taps)
    uint64_t ring_in;   // const float* 3 x conv_dim pre-history, oldest first (C_0: read-only pre-commit)
    uint64_t ring_out;  // float* 3 x conv_dim post-commit pre-history (0 = leave C_0 untouched)
    uint64_t conv_tree; // float* [M+1][conv_dim] the tree's own conved+normalised rows (norm pass writes, others read)
    uint64_t rec_out;   // float* [M+1][nv][dv] per-node raw outputs the verifier scores (0 = skip)
    uint32_t stride_in; // floats between rows of raw_in
    uint32_t conv_dim;  // 2*nk*dk + nv*dv
    uint32_t conv_k;    // causal conv width K in [1, 4]; GDN uses 4
    int32_t node_bias;  // GdnDesc row of node m is (m + node_bias); 0 = node-indexed planes, -1 = token rows
    uint32_t flags;     // Flag bits below
    float rec_scale;    // optional output scale applied to rec_out (0.0f = 1.0f)
};
static_assert(sizeof(VjGdnTreePlan) == 88 && offsetof(VjGdnTreePlan, stride_in) == 64 &&
              offsetof(VjGdnTreePlan, conv_dim) == 68 && offsetof(VjGdnTreePlan, node_bias) == 76 &&
              offsetof(VjGdnTreePlan, flags) == 80 && offsetof(VjGdnTreePlan, rec_scale) == 84,
              "GDN tree launch plan ABI");

constexpr uint32_t kPlanFlagFusedBa  = 1u;  // alpha/beta row stride is 2*nv (fused [beta | alpha])

// Plan flags. No bit is defined yet: the kernels refuse a non-zero value rather than silently ignoring a meaning
// they do not implement, so a future mode has to be taught to every entry point at once.
//
// Why the tree owns its conv plane instead of reading GdnDesc::conv: the chain's conv rows are raw (the sequential
// delta kernel L2-normalises q and k inside its own row step) and the tree needs normalised rows. Normalising
// inside verify cost 32 B of VGPR spill -- a private segment the loader gate rightly refuses -- so the
// normalisation is a separate 240 x 256 pass (vj_gdn_tree_norm_kernel) that seeds conv_tree from the chain's rows.

// GdnDesc row of node m. The engine's planes are token-major and node m is candidate token m-1 (node 0 is the
// frozen root and has no row of its own), so it publishes node_bias = -1 rather than biasing a pointer, which
// could point before the arena.
VJ_SPEC_HD uint32_t tree_row(int32_t m, int32_t node_bias) {
    const int32_t r = m + node_bias;
    return (r < 0) ? 0u : static_cast<uint32_t>(r);
}

// ---- tree scalar maths (shared verbatim by the kernels and the oracle) -------------------------------------
VJ_SPEC_HD uint32_t tree_depth(const int32_t* pa, uint32_t m) {
    uint32_t d = 0;
    for (int32_t c = static_cast<int32_t>(m); c != 0; c = pa[c]) ++d;
    return d;
}
// Ancestor `lag` steps up the parent chain; the caller guarantees lag <= tree_depth(pa, m), so the result is a
// node id in [1, m-1].
VJ_SPEC_HD int32_t tree_ancestor(const int32_t* pa, uint32_t m, uint32_t lag) {
    int32_t c = static_cast<int32_t>(m);
    for (uint32_t s = 0; s < lag; ++s) c = pa[c];
    return c;
}
// Log-decay of one token: g_m = softplus(alpha + dt_bias) * ssm_a <= 0, so ell_m = sum of path log-decays <= 0
// and every Gamma = exp(ell_m - ell_j) lands in (0, 1]. Only the *difference* is ever exponentiated: exp(ell_m)
// alone underflows to 0 (or to a denormal) after ~90 nats, and exp(ell_m) / exp(ell_j) would then be 0/0.
VJ_SPEC_HD float gdn_log_decay(float alpha, float dt_bias, float ssm_a) {
    return vmmath::softplus(alpha + dt_bias) * ssm_a;
}
VJ_SPEC_HD float gdn_decay(float alpha, float dt_bias, float ssm_a) {
    return expf(gdn_log_decay(alpha, dt_bias, ssm_a));
}
// The SEQUENTIAL KERNEL's own decay, not the oracle's: vj_universal_vm.hip gdn_delta computes
// __expf(softplus(alpha + dt_bias) * ssm_a), and __expf is the hardware exponential, not expf. The two disagree in
// the last bit for a large fraction of inputs, which is exactly the ULP gap that stops Mode B from reproducing the
// chain; every consumer that has to match the device chain uses this one. On the host the two are the same call,
// so the CPU oracle stays self-consistent either way.
VJ_SPEC_HD float gdn_decay_chain(float alpha, float dt_bias, float ssm_a) {
#if defined(__HIPCC__) || defined(__HIP__)
    return __expf(gdn_log_decay(alpha, dt_bias, ssm_a));
#else
    return expf(gdn_log_decay(alpha, dt_bias, ssm_a));
#endif
}
VJ_SPEC_HD float gdn_gamma(float ell_m, float ell_j) { return expf(ell_m - ell_j); }

// Canonical key-dimension reduction. The 128-key dot of every GDN column is split into kLaneGroups slices of
// dk / kLaneGroups contiguous rows -- one per lane of the wave64 group that owns the column -- each slice summed
// left to right, then combined with the XOR butterfly (8, 4, 2, 1). 0 ULP parity needs one reduction order on
// both sides of the comparison, so this is the order the oracle, the verify kernel and the Mode B replay use.
VJ_SPEC_HD float gdn_slice_dot(const float* s, const float* k, uint32_t n) {
    float a = 0.0f;
    for (uint32_t i = 0; i < n; ++i) a = fmaf(s[i], k[i], a);
    return a;
}
VJ_SPEC_HD float gdn_sum16(const float* p) {
    const float a0 = p[0] + p[8], a1 = p[1] + p[9], a2 = p[2] + p[10], a3 = p[3] + p[11];
    const float a4 = p[4] + p[12], a5 = p[5] + p[13], a6 = p[6] + p[14], a7 = p[7] + p[15];
    const float b0 = a0 + a4, b1 = a1 + a5, b2 = a2 + a6, b3 = a3 + a7;
    const float c0 = b0 + b2, c1 = b1 + b3;
    return c0 + c1;
}
VJ_SPEC_HD float gdn_col_dot(const float* s, const float* k, uint32_t dk) {
    const uint32_t n = dk / kLaneGroups;
    float p[kLaneGroups];
    for (uint32_t g = 0; g < kLaneGroups; ++g) p[g] = gdn_slice_dot(s + g * n, k + g * n, n);
    return gdn_sum16(p);
}
// One chronological chain step on one value column of one v-head: S = g S, delta = beta (v - S^T k),
// S = S + k delta. This is vmmath::gdn_column without the L2 norm (the conv pre-pass already folded it in), and
// it is the parity definition: the sequential oracle and the Mode B tape replay both call it, so the two can
// only differ through their inputs. Written as plain product-plus so the compiler contracts host and device
// identically.
VJ_SPEC_HD void gdn_col_step(float* s, const float* k, float v, float g, float b, uint32_t dk) {
    for (uint32_t i = 0; i < dk; ++i) s[i] = s[i] * g;
    const float pred = gdn_col_dot(s, k, dk);
    const float delta = b * (v - pred);
    // fmaf, not s + k*delta: the device chain folds the update with a single-rounding fma (vj_universal_vm.hip
    // gdn_delta), and the plain product-plus form alone moves the state by ~1.2e-7 over an 8-node path, which is a
    // second, independent ULP source from the reduction order.
    for (uint32_t i = 0; i < dk; ++i) s[i] = fmaf(k[i], delta, s[i]);
}

// ---- plan accessors ----------------------------------------------------------------------------------------
inline const vm::GdnDesc* plan_gdn(const VjGdnTreePlan& p) {
    return reinterpret_cast<const vm::GdnDesc*>(static_cast<uintptr_t>(p.gdn));
}
inline const vm::VjVmTreeDesc* plan_tree(const VjGdnTreePlan& p) {
    return reinterpret_cast<const vm::VjVmTreeDesc*>(static_cast<uintptr_t>(p.tree));
}
inline const float* plan_floats(uint64_t va) { return reinterpret_cast<const float*>(static_cast<uintptr_t>(va)); }
inline float* plan_mut_floats(uint64_t va) { return reinterpret_cast<float*>(static_cast<uintptr_t>(va)); }

// Ordered accepted path of node a: the ancestors of a in ascending node id, which is also chronological order
// because pa[m] < m (a DFS pre-order). Returns the path length; `path` holds up to kMaxNodes ids.
VJ_SPEC_HD uint32_t tree_path(const int32_t* pa, uint32_t a, uint32_t* path) {
    uint32_t n = 0;
    for (uint32_t m = 1; m <= a; ++m) {
        int32_t c = static_cast<int32_t>(a);
        while (c > static_cast<int32_t>(m)) c = pa[c];
        if (c == static_cast<int32_t>(m)) path[n++] = m;
    }
    return n;
}

// ============================================================================================================
// Host FP32 reference: the twin of the three kernels. Same expressions, same order, same tape.
// ============================================================================================================

// Concrete conv tap of node m at lag (1..conv_k-1): a node id, or -1 with the frozen-ring slot that supplies it.
inline int32_t conv_tap(const int32_t* pa, uint32_t m, uint32_t lag, uint32_t* ring_slot) {
    const uint32_t d = tree_depth(pa, m);
    if (lag <= d) return tree_ancestor(pa, m, lag);
    const uint32_t back = lag - d;   // 1..3: absolute position -back, ring slot (kRingRows - back)
    *ring_slot = kRingRows - back;
    return -1;
}

// Tree conv1d pre-pass: conv node rows out of the M sampled raw rows plus the frozen ring. Writes node rows
// 1..M of GdnDesc::conv only; C_0 is read, never written.
inline void tree_conv_ref(const VjGdnTreePlan& plan) {
    const vm::VjVmTreeDesc& t = *plan_tree(plan);
    const int32_t* pa = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(t.tree_pa_ptr));
    const float* w = plan_floats(plan.conv_w);
    const float* raw = plan_floats(plan.raw_in);
    const float* ring = plan_floats(plan.ring_in);
    float* conv = plan_mut_floats(plan.conv_tree);
    const uint32_t M = t.batch_tokens, K = plan.conv_k, cd = plan.conv_dim;
    const int32_t nb = plan.node_bias;
    float taps[kRingRows];
    for (uint32_t m = 1; m <= M; ++m) {
        for (uint32_t ch = 0; ch < cd; ++ch) {
            // Taps oldest first, as vmmath::gdn_conv_channel consumes them; lag 0 is x_m itself.
            for (uint32_t t = 0; t + 1u < K; ++t) {
                uint32_t slot = 0;
                const int32_t src = conv_tap(pa, m, K - 1u - t, &slot);
                taps[t] = (src < 0) ? ring[static_cast<uint64_t>(ch) * kRingRows + slot]
                                    : raw[static_cast<uint64_t>(tree_row(src, nb)) * plan.stride_in + ch];
            }
            const float x = raw[static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * plan.stride_in + ch];
            conv[static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * cd + ch] =
                vmmath::gdn_conv_channel(taps, w + ch * K, x, K);
        }
    }
}

// Frozen-root differential GDN verify: one streaming read of S_0 per column, zero writes to S_0, the FP32 tape
// and the per-node raw outputs as the only output. Implements the equation as specified:
//   ell_m = ell_pa(m) + g_m
//   L_{m,j} = beta_m Gamma_{j->m} <k_j, k_m>   (j strictly ancestor)
//   A_{m,j} =        Gamma_{j->m} <k_j, q_m>   (j ancestor or j == m)
//   p_m = S_0 k_m,  y0_m = S_0 q_m
//   u_m = beta_m (v_m - Gamma_{0->m} p_m) - sum_{j<m} L_{m,j} u_j     (zero-inversion forward substitution)
//   o_m = Gamma_{0->m} y0_m + sum_{j<=m} A_{m,j} u_j
inline void tree_verify_ref(const VjGdnTreePlan& plan) {
    const vm::GdnDesc& d = *plan_gdn(plan);
    const vm::VjVmTreeDesc& t = *plan_tree(plan);
    const int32_t* pa = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(t.tree_pa_ptr));
    float* tape = reinterpret_cast<float*>(static_cast<uintptr_t>(t.gdn_tape_ptr));
    const float* conv = plan_floats(plan.conv_tree);
    const float* alpha = plan_floats(d.alpha);
    const float* beta = plan_floats(d.beta);
    const float* dt = plan_floats(d.dt_bias);
    const float* ssm = plan_floats(d.a);
    const float* s0 = plan_floats(d.state);
    float* rec = plan.rec_out ? plan_mut_floats(plan.rec_out) : nullptr;
    const uint32_t M = t.batch_tokens, nk = d.nk, nv = d.nv, dk = d.dk, dv = d.dv;
    const uint32_t ab_stride = (plan.flags & kPlanFlagFusedBa) ? (2u * nv) : nv;
    const int32_t nb = plan.node_bias;
    const float rscale = (plan.rec_scale != 0.0f) ? plan.rec_scale : 1.0f;
    if (M == 0u || M > kMaxNodes) return;

    for (uint32_t h = 0; h < nv; ++h) {
        const uint32_t hk = h % nk;
        const float* qrows = conv + static_cast<uint64_t>(hk) * dk;
        const float* krows = conv + static_cast<uint64_t>(nk) * dk + static_cast<uint64_t>(hk) * dk;
        const float* vrows = conv + 2ull * nk * dk + static_cast<uint64_t>(h) * dv;
        const uint64_t row_step = plan.conv_dim;
        float* base = tape + static_cast<uint64_t>(h) * (M + 1u) * tape_record_floats(dk, dv);

        // Path log-decays and the tape's per-node scalars / vectors.
        float ell[kNodePlane];
        ell[0] = 0.0f;
        for (uint32_t m = 1; m <= M; ++m) {
            float* r = base + static_cast<uint64_t>(m) * tape_record_floats(dk, dv);
            const float am = alpha[static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * ab_stride + h];
            ell[m] = ell[pa[m]] + gdn_log_decay(am, dt[h], ssm[h]);
            r[kTapeAlpha] = am;
            r[kTapeBeta] = vmmath::sigmoid(beta[static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * ab_stride + h]);
            r[kTapeEll] = ell[m];
            r[kTapeEll + 1u] = 0.0f;
            for (uint32_t i = 0; i < dk; ++i)
                r[tape_k_off() + i] =
                    krows[static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * row_step + i];
            for (uint32_t j = 0; j < dv; ++j)
                r[tape_v_off(dk) + j] =
                    vrows[static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * row_step + j];
        }
        // Pair dots that do not depend on the value column: <k_j, k_m> and <k_j, q_m> over the ancestor pairs.
        float kk[kNodePlane][kNodePlane], kq[kNodePlane][kNodePlane];
        for (uint32_t m = 1; m <= M; ++m) {
            const float* km = krows + static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * row_step;
            const float* qm = qrows + static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * row_step;
            const uint32_t dep = tree_depth(pa, m);
            for (uint32_t lag = 0; lag <= dep; ++lag) {
                const int32_t j = tree_ancestor(pa, m, lag);   // lag 0 == m itself
                const float* kj = krows + static_cast<uint64_t>(tree_row(j, nb)) * row_step;
                if (j != static_cast<int32_t>(m)) kk[j][m] = gdn_col_dot(kj, km, dk);
                kq[j][m] = gdn_col_dot(kj, qm, dk);
            }
        }
        for (uint32_t j = 0; j < dv; ++j) {
            const float* scol = s0 + (static_cast<uint64_t>(h) * dv + j) * dk;
            float u[kNodePlane];
            u[0] = 0.0f;
            for (uint32_t m = 1; m <= M; ++m) {
                float* r = base + static_cast<uint64_t>(m) * tape_record_floats(dk, dv);
                const float* km = krows + static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * row_step;
                const float* qm = qrows + static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * row_step;
                const float pm = gdn_col_dot(scol, km, dk);
                const float y0 = gdn_col_dot(scol, qm, dk);
                const float g0 = gdn_gamma(ell[m], 0.0f);
                const uint32_t dep = tree_depth(pa, m);
                float lsum = 0.0f, asum = 0.0f;                       // strict ancestors, lag dep..1
                for (uint32_t t = dep + 1u; t-- > 1u;) {
                    const int32_t q = tree_ancestor(pa, m, t);
                    const float gq = gdn_gamma(ell[m], ell[q]);
                    lsum += r[kTapeBeta] * gq * kk[q][m] * u[q];
                    asum += gq * kq[q][m] * u[q];
                }
                const float acc = r[kTapeBeta] * (r[tape_v_off(dk) + j] - g0 * pm) - lsum;
                const float o = g0 * y0 + kq[m][m] * acc + asum;       // A_{m,m} = Gamma_{m->m} <k_m, q_m>
                u[m] = acc;
                r[tape_u_off(dk, dv) + j] = acc;
                if (rec) rec[(static_cast<uint64_t>(nb == -1 ? (m - 1u) : m) * nv + h) * dv + j] = o * rscale;
            }
        }
    }
}

// Deferred commit of the accepted node a. a == 0 writes nothing at all (0-byte no-op). Mode 1 (Mode A) is the
// single-pass low-rank form S_a = Gamma_{0->a} S_0 + sum_j Gamma_{j->a} u_j k_j^T; Mode 0 (Mode B) replays the
// tape chronologically with gdn_col_step so the register chrono is the sequential chain's, bit for bit. The
// commit is also where the conv ring finally moves: the three newest raw projections of the accepted path become
// the pre-history C_a (C_0 is read before it is written, so an in-place ring is safe).
inline void tree_commit_ref(const VjGdnTreePlan& plan) {
    const vm::GdnDesc& d = *plan_gdn(plan);
    const vm::VjVmTreeDesc& t = *plan_tree(plan);
    const uint32_t a = t.commit_node_a;
    if (a == 0u) return;
    const int32_t* pa = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(t.tree_pa_ptr));
    const float* tape = plan_floats(t.gdn_tape_ptr);
    const float* conv = plan_floats(plan.conv_tree);
    const float* dt = plan_floats(d.dt_bias);
    const float* ssm = plan_floats(d.a);
    float* state = plan_mut_floats(d.state);
    float* out = d.out ? plan_mut_floats(d.out) : nullptr;
    const uint32_t M = t.batch_tokens, nk = d.nk, nv = d.nv, dk = d.dk, dv = d.dv;
    const int32_t nb = plan.node_bias;
    uint32_t path[kMaxNodes];
    const uint32_t np = tree_path(pa, a, path);

    for (uint32_t h = 0; h < nv; ++h) {
        const uint32_t hk = h % nk;
        const float* base = tape + static_cast<uint64_t>(h) * (M + 1u) * tape_record_floats(dk, dv);
        const float* qa = conv + static_cast<uint64_t>(tree_row(static_cast<int32_t>(a), nb)) * plan.conv_dim +
                          static_cast<uint64_t>(hk) * dk;
        float s[kMaxGdnDim];
        for (uint32_t j = 0; j < dv; ++j) {
            float* scol = state + (static_cast<uint64_t>(h) * dv + j) * dk;
            for (uint32_t i = 0; i < dk; ++i) s[i] = scol[i];
            if (t.commit_mode == 0u) {
                for (uint32_t e = 0; e < np; ++e) {
                    const float* r = base + static_cast<uint64_t>(path[e]) * tape_record_floats(dk, dv);
                    gdn_col_step(s, r + tape_k_off(), r[tape_v_off(dk) + j],
                                 gdn_decay_chain(r[kTapeAlpha], dt[h], ssm[h]),
                                 r[kTapeBeta], dk);
                }
            } else {
                const float* ra = base + static_cast<uint64_t>(a) * tape_record_floats(dk, dv);
                const float ell_a = ra[kTapeEll];
                const float g0 = gdn_gamma(ell_a, 0.0f);
                for (uint32_t i = 0; i < dk; ++i) s[i] = g0 * s[i];
                for (uint32_t e = 0; e < np; ++e) {
                    const float* r = base + static_cast<uint64_t>(path[e]) * tape_record_floats(dk, dv);
                    const float gu = gdn_gamma(ell_a, r[kTapeEll]) * r[tape_u_off(dk, dv) + j];
                    for (uint32_t i = 0; i < dk; ++i) s[i] = fmaf(gu, r[tape_k_off() + i], s[i]);
                }
            }
            for (uint32_t i = 0; i < dk; ++i) scol[i] = s[i];
            if (out) out[static_cast<uint64_t>(h) * dv + j] = gdn_col_dot(s, qa, dk);
        }
    }

    // The conv pre-history moves with the same commit: the accepted path's three newest raw projections become the
    // ring's newest, middle and oldest rows, with the surviving old rows where the path is shorter than three.
    if (plan.ring_out != 0u && plan.ring_in != 0u) {
        const float* ring_in = plan_floats(plan.ring_in);
        const float* raw = plan_floats(plan.raw_in);
        float* ring_out = plan_mut_floats(plan.ring_out);
        const int32_t p1 = pa[a];
        const int32_t p2 = (p1 != 0) ? pa[p1] : 0;
        const uint32_t cd = plan.conv_dim;
        for (uint32_t ch = 0; ch < cd; ++ch) {
            const float old1 = ring_in[static_cast<uint64_t>(ch) * kRingRows + 1u];
            const float old2 = ring_in[static_cast<uint64_t>(ch) * kRingRows + 2u];
            ring_out[static_cast<uint64_t>(ch) * kRingRows] =
                (p2 != 0) ? raw[static_cast<uint64_t>(tree_row(p2, nb)) * plan.stride_in + ch] : old1;
            ring_out[static_cast<uint64_t>(ch) * kRingRows + 1u] =
                (p1 != 0) ? raw[static_cast<uint64_t>(tree_row(p1, nb)) * plan.stride_in + ch] : old2;
            ring_out[static_cast<uint64_t>(ch) * kRingRows + 2u] =
                raw[static_cast<uint64_t>(tree_row(static_cast<int32_t>(a), nb)) * plan.stride_in + ch];
        }
    }
}

// Sequential FP32 chain over the accepted path: the independent parity oracle. It reads the conv rows, the raw
// alpha/beta planes and S_0 directly (never the tape), so agreement with Mode B is evidence and not tautology.
// Writes state_out [nv][dv][dk] and, when out is non-null, the accepted node's output [nv][dv].
inline void tree_chain_ref(const VjGdnTreePlan& plan, uint32_t a, float* state_out, float* out) {
    const vm::GdnDesc& d = *plan_gdn(plan);
    const vm::VjVmTreeDesc& t = *plan_tree(plan);
    const int32_t* pa = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(t.tree_pa_ptr));
    const float* conv = plan_floats(plan.conv_tree);
    const float* alpha = plan_floats(d.alpha);
    const float* beta = plan_floats(d.beta);
    const float* dt = plan_floats(d.dt_bias);
    const float* ssm = plan_floats(d.a);
    const float* s0 = plan_floats(d.state);
    const uint32_t nk = d.nk, nv = d.nv, dk = d.dk, dv = d.dv;
    const int32_t nb = plan.node_bias;
    uint32_t path[kMaxNodes];
    const uint32_t np = tree_path(pa, a, path);
    for (uint32_t h = 0; h < nv; ++h) {
        const uint32_t hk = h % nk;
        const float* krows = conv + static_cast<uint64_t>(nk) * dk + static_cast<uint64_t>(hk) * dk;
        const float* vrows = conv + 2ull * nk * dk + static_cast<uint64_t>(h) * dv;
        const float* qa = conv + static_cast<uint64_t>(tree_row(static_cast<int32_t>(a), nb)) * plan.conv_dim +
                          static_cast<uint64_t>(hk) * dk;
        float s[kMaxGdnDim];
        for (uint32_t j = 0; j < dv; ++j) {
            for (uint32_t i = 0; i < dk; ++i) s[i] = s0[(static_cast<uint64_t>(h) * dv + j) * dk + i];
            for (uint32_t e = 0; e < np; ++e) {
                const uint32_t m = path[e];
                const float* km = krows + static_cast<uint64_t>(m) * plan.conv_dim;
                const float v = vrows[static_cast<uint64_t>(m) * plan.conv_dim + j];
                gdn_col_step(s, km, v, gdn_decay_chain(alpha[static_cast<uint64_t>(m) * nv + h], dt[h], ssm[h]),
                             vmmath::sigmoid(beta[static_cast<uint64_t>(m) * nv + h]), dk);
            }
            for (uint32_t i = 0; i < dk; ++i) state_out[(static_cast<uint64_t>(h) * dv + j) * dk + i] = s[i];
            if (out) out[static_cast<uint64_t>(h) * dv + j] = gdn_col_dot(s, qa, dk);
        }
    }
}

}  // namespace vmspec
}  // namespace vegajet
