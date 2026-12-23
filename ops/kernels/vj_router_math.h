// vj_router_math.h -- DeepSeek-V4.1-Flash-1214 router / FFN-clamp math, host + device.
//
// Single source of truth for the numerics of:
//   sqrtsoftplus scoring, noaux_tc bias selection, norm_topk_prob renormalisation,
//   route_scale, the optional Nucleus Top-p tail-skip, the swiglu_limit clamp, and the
//   norm_eps=1e-20 RMSNorm guard.
//
// Compiled four ways from the same text:
//   * device  : hipcc -offload-arch=gfx906  (vj_router_sqrtsoftplus_topp.hip)
//   * host    : g++ -O2                    (test_router_cpu.cpp)
// so the CPU parity harness exercises the identical arithmetic and the identical
// selection rule as the wave64 kernel. Only the cross-lane reduction tree differs in
// implementation (shuffle vs. array), not in result: see vj_sel_combine's
// associativity/commutativity note in REPORT.md.
//
// Equations and their model.py line numbers are in MATH_SPEC.md.
//
// Everything is deliberately model-agnostic: n_experts, top_k, gate_temp, route_scale,
// top_p_threshold, min_k and swiglu_limit are all runtime values.

#ifndef VJ_ROUTER_MATH_H
#define VJ_ROUTER_MATH_H

#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define VJ_HD __host__ __device__ __forceinline__
#define VJ_HD_NI __host__ __device__ inline
#define VJ_DEV __device__
#define VJ_UNROLL _Pragma("unroll")
#else
#define VJ_HD inline
#define VJ_HD_NI inline
#define VJ_DEV
#define VJ_UNROLL
#endif

// ---------------------------------------------------------------------------
// Configuration bounds. Model-agnostic: these only bound what fits in registers.
// ---------------------------------------------------------------------------

// gfx906 executes wave64. lds=0: every expert candidate lives in a VGPR.
#define VJ_ROUTER_WAVE 64

// Largest supported routed-expert count is VJ_ROUTER_MAX_R * VJ_ROUTER_WAVE.
#define VJ_ROUTER_MAX_R 6                       // 6 * 64 = 384 experts
// Largest supported top_k. Kept tight for the 384-expert case.
#define VJ_ROUTER_MAX_K 8

// General selector, 76-byte ABI: byte 44 holds E (at most 384) in the
// low half and an optional physical row pitch in floats in the high half.
// Compact callers, including HIP launches, retain the original word.
VJ_HD uint32_t vj_router_shape(uint32_t experts, uint32_t logits_stride) {
    return experts | (logits_stride == experts ? 0u : logits_stride << 16);
}
VJ_HD uint32_t vj_router_experts(uint32_t shape) { return shape & 0xffffu; }
VJ_HD uint64_t vj_router_row_offset(uint32_t shape, uint32_t tok) {
    const uint32_t stride = shape >> 16;
    return uint64_t(tok) * (stride ? stride : vj_router_experts(shape));
}

// PyTorch F.softplus(beta=1) default, used verbatim by model.py:819.
#define VJ_SOFTPLUS_THRESHOLD 20.0f
// model.py:827 -- the literal guard, deliberately NOT norm_eps.
#define VJ_TOPK_RENORM_EPS 1e-20f

// ---------------------------------------------------------------------------
// Scalar activations
// ---------------------------------------------------------------------------

// PyTorch F.softplus with beta=1, threshold=20:
//     softplus(a) = (a * beta) > threshold ? a : log1p(exp(a * beta)) / beta
// Both halves matter (MATH_SPEC.md sec 1): dropping the threshold overflows to inf for
// a > 88.7, and replacing log1p with log(1 + exp(a)) collapses to 0 for a < ~-17.
VJ_HD float vj_softplus(float a) {
#if defined(__HIPCC__) && defined(VJ_ROUTER_FAST_MATH)
    // 2-ulp-class expf/logf path, opt-in only; measured divergence in REPORT.md.
    return (a > VJ_SOFTPLUS_THRESHOLD) ? a : __logf(1.0f + __expf(a));
#else
    return (a > VJ_SOFTPLUS_THRESHOLD) ? a : log1pf(expf(a));
#endif
}

// sqrtsoftplus, model.py:819 -- `F.softplus(scores).sqrt()`.
VJ_HD float vj_sqrtsoftplus(float a) { return sqrtf(vj_softplus(a)); }

// F.silu(v) = v * sigmoid(v) = v / (1 + exp(-v)). Same expression as the SwiGLU site
// already in vj_moe_dot8.hip:242 (gu.x / (1.0f + __expf(-gu.x))).
VJ_HD float vj_silu(float v) {
#if defined(__HIPCC__) && defined(VJ_ROUTER_FAST_MATH)
    return v / (1.0f + __expf(-v));
#else
    return v / (1.0f + expf(-v));
#endif
}

// ---------------------------------------------------------------------------
// swiglu_limit clamp -- model.py:847-850, for the vj_moe_dot8.hip SwiGLU site.
//
//     if self.swiglu_limit > 0:
//         up   = torch.clamp(up,   min=-L, max=+L)
//         gate = torch.clamp(gate,            max=+L)      <-- upper bound ONLY
//     x = F.silu(gate) * up
//
// L <= 0 disables both clamps (the reference's `if self.swiglu_limit > 0`).
// ---------------------------------------------------------------------------

// Clamp only, in place. Exact, no transcendentals.
VJ_HD void vj_swiglu_clamp(float& gate, float& up, float limit) {
    if (limit > 0.0f) {
        gate = (gate < limit) ? gate : limit;            // gate: upper only
        up = (up < -limit) ? -limit : ((up > limit) ? limit : up);  // up: both sides
    }
}

// Clamp + SwiGLU. One-line drop-in for the four identical SwiGLU sites in
// vj_moe_dot8.hip (lines 242, 301, 361, 499):
//     sm_y[i] = vj_swiglu_apply(gu.x, gu.y, swiglu_limit);
// Equivalent to the existing `(gu.x / (1.0f + __expf(-gu.x))) * gu.y` when limit <= 0.
VJ_HD float vj_swiglu_apply(float gate, float up, float limit) {
    vj_swiglu_clamp(gate, up, limit);
    return vj_silu(gate) * up;
}

// ---------------------------------------------------------------------------
// RMSNorm guard -- model.py:281-291, with norm_eps = 1e-20.
//     rms_inv = rsqrt(mean(x*x) + eps)
// fp32 in, fp32 out; eps must be held in fp32 (an fp16 eps flushes to 0 and an
// all-zero row becomes NaN -- MATH_SPEC.md sec 6).
// ---------------------------------------------------------------------------
VJ_HD float vj_rsqrt(float v) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return rsqrtf(v);                       // hardware reciprocal sqrt, fp32
#else
    return 1.0f / sqrtf(v);                 // host: glibc has no rsqrtf
#endif
}

VJ_HD float vj_rmsnorm_inv(float sumsq_over_dim, float eps) {
    return vj_rsqrt(sumsq_over_dim + eps);
}

VJ_HD float vj_rmsnorm_apply(float x, float sumsq_over_dim, float eps, float weight) {
    return weight * (x * vj_rmsnorm_inv(sumsq_over_dim, eps));
}

// ---------------------------------------------------------------------------
// Top-K selection over (score + bias), weights from the unbiased score.
// ---------------------------------------------------------------------------

// One lane's argmax candidate: selection key, unbiased score, global expert id.
struct VjSel {
    float sel;   // sigma_e + b_e   (what gets ranked)
    float raw;   // sigma_e         (what becomes the weight)
    int   idx;   // global expert id, -1 if this lane has no live candidate
};

// The reduction operator for the cross-lane argmax.
//
// Associative and commutative: it picks the maximum `sel`, ties broken by the lowest
// global expert index. `raw` is a payload that always travels with its own `sel`, so it
// cannot be separated from the winner. Therefore any reduction tree over the 64 lanes
// produces the same (sel, raw, idx) triple, which is what lets the gfx906 shuffle tree
// and the host array tree in test_router_cpu.cpp be the same function.
VJ_HD VjSel vj_sel_combine(VjSel a, VjSel b) {
    if (b.sel > a.sel) return b;
    if (b.sel < a.sel) return a;
    // Exact fp32 tie on the selection key -> lowest expert index wins. -1 (dead lane)
    // loses to every real expert.
    if (b.idx >= 0 && (a.idx < 0 || b.idx < a.idx)) return b;
    return a;
}

VJ_HD VjSel vj_sel_dead() {
    VjSel d;
    d.sel = -INFINITY;
    d.raw = 0.0f;
    d.idx = -1;
    return d;
}

// Per-lane score computation. Lane `lane` owns experts [lane*R, lane*R + R).
// Out-of-range experts (n_experts not a multiple of 64, e.g. 160) are dead.
//   sel_out[c] : sigma + bias    (selection key)
//   raw_out[c] : sigma           (unbiased weight source)
//   gid_out[c] : global expert id, or -1 for a padding slot
template <int R>
VJ_HD void vj_router_lane_scores(const float* __restrict__ logits,  // [n_experts]
                                 const float* __restrict__ bias,    // [n_experts]
                                 int n_experts, int lane, float gate_temp,
                                 float* sel_out, float* raw_out, int* gid_out) {
VJ_UNROLL
    for (int c = 0; c < R; ++c) {
        const int g = lane * R + c;
        if (g < n_experts) {
            // model.py:813 -- the gate_temp divide happens BEFORE softplus.
            const float z = logits[g] / gate_temp;
            const float s = vj_sqrtsoftplus(z);
            raw_out[c] = s;
            sel_out[c] = s + bias[g];   // model.py:824 -- noaux_tc: bias steers only
            gid_out[c] = g;
        } else {
            raw_out[c] = 0.0f;
            sel_out[c] = -INFINITY;
            gid_out[c] = -1;
        }
    }
}

// This lane's live argmax.
template <int R>
VJ_HD VjSel vj_router_lane_best(const float* sel, const float* raw, const int* gid) {
    VjSel m = vj_sel_dead();
VJ_UNROLL
    for (int c = 0; c < R; ++c) {
        VjSel k;
        k.sel = sel[c];
        k.raw = raw[c];
        k.idx = gid[c];
        m = vj_sel_combine(m, k);
    }
    return m;
}

// Retire the winner so the next extraction cannot pick it again. The winner is uniform
// across the wave, and owner = m.idx / R with slot = m.idx % R; comparing gid against
// m.idx avoids a runtime divide and keeps the array indices compile-time constants
// (no spill, no dynamic register indexing).
template <int R>
VJ_HD void vj_router_retire(float* sel, const int* gid, int win) {
VJ_UNROLL
    for (int c = 0; c < R; ++c) {
        if (gid[c] == win) sel[c] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Post-selection math, shared verbatim by the CPU harness and the kernel:
// renormalisation + route_scale (model.py:826-828) and the optional Nucleus Top-p
// tail-skip (MATH_SPEC.md sec 5). All values are wave-uniform.
// ---------------------------------------------------------------------------

// Compare-exchange: swap positions a,b if b must precede a in weight-descending order,
// ties broken by the lower expert index (padding idx = -1 sorts last).
VJ_HD void vj_cex(float* w, int* idx, int a, int b) {
    const bool swap = (w[b] > w[a]) ||
                      (w[b] == w[a] && idx[b] >= 0 && (idx[a] < 0 || idx[b] < idx[a]));
    if (swap) {
        const float tw = w[a];
        w[a] = w[b];
        w[b] = tw;
        const int ti = idx[a];
        idx[a] = idx[b];
        idx[b] = ti;
    }
}

// Sort (w, idx) by w descending using an odd-even transposition network: K rounds of
// K/2 compare-exchanges, every pair index a compile-time constant after unrolling.
//
// This is a sorting network on purpose. An insertion sort would need a data-dependent
// inner loop, i.e. dynamic indexing into a local array, which on gfx906 means a
// scratch-backed array and a `private_segment_fixed_size > 0` gate failure. Every index
// here is constant, so w[]/idx[] stay in VGPRs and scratch stays at 0 bytes.
template <int K>
VJ_HD void vj_sort_desc(float* w, int* idx) {
    if (K == 3) {
        vj_cex(w, idx, 0, 1);
        vj_cex(w, idx, 1, 2);
        vj_cex(w, idx, 0, 1);
    } else if (K == 6) {
        vj_cex(w, idx, 0, 5);
        vj_cex(w, idx, 1, 3);
        vj_cex(w, idx, 2, 4);
        vj_cex(w, idx, 1, 2);
        vj_cex(w, idx, 3, 4);
        vj_cex(w, idx, 0, 3);
        vj_cex(w, idx, 2, 5);
        vj_cex(w, idx, 0, 1);
        vj_cex(w, idx, 2, 3);
        vj_cex(w, idx, 4, 5);
        vj_cex(w, idx, 1, 2);
        vj_cex(w, idx, 3, 4);
    } else {
VJ_UNROLL
        for (int round = 0; round < K; ++round) {
VJ_UNROLL
            for (int p = 0; p < K / 2; ++p) {
                vj_cex(w, idx, 2 * p, 2 * p + 1);
            }
VJ_UNROLL
            for (int p = 0; p < (K - 1) / 2; ++p) {
                vj_cex(w, idx, 2 * p + 1, 2 * p + 2);
            }
        }
    }
}

// Keep the FP32 sum in selection-rank order even when the divisions are lane-parallel.
template <int K>
VJ_HD float vj_router_weight_denom(const float* win_raw, int kk) {
    float sum = 0.0f;
VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        if (j < kk) sum += win_raw[j];
    }
    return sum + VJ_TOPK_RENORM_EPS;
}

VJ_HD float vj_router_weight(float raw, float denom, float route_scale) {
    // A true divide, not a reciprocal multiply: x * (1/s) rounds differently.
    return (raw / denom) * route_scale;
}

// Optional top-p on already normalized/scaled weights. Keep the smallest prefix
// with cumsum >= threshold * total and length >= min_k; zero-fill the tail.
template <int K>
VJ_HD int vj_router_finish_weights(int* idx, float* w, int kk, float route_scale,
                                   float top_p_threshold, int min_k, int renorm_after_top_p,
                                   int* out_idx, float* out_w) {
    int k_eff = kk;

    if (top_p_threshold > 0.0f) {
        // Order by WEIGHT, not by the selection key: the key carries the noaux_tc bias
        // and can rank two experts opposite to their unbiased weights.
        vj_sort_desc<K>(w, idx);

        // The cut is relative to the total kept mass (== route_scale when norm_topk_prob
        // is on), NOT the absolute value: w is already scaled by route_scale (1.5 for
        // DS41), so comparing cum against p directly would cross 0.92 after one expert.
        float total = 0.0f;
VJ_UNROLL
        for (int j = 0; j < K; ++j) {
            if (j < kk) total += w[j];
        }
        const float target = top_p_threshold * total;

        float cum = 0.0f;
        int   cut = kk;
        bool  done = false;
VJ_UNROLL
        for (int j = 0; j < K; ++j) {
            if (j < kk && !done) {
                cum += w[j];
                if (cum >= target && (j + 1) >= min_k) {
                    cut = j + 1;
                    done = true;
                }
            }
        }
        k_eff = cut;

        if (renorm_after_top_p && cut < kk) {
            float kept = 0.0f;
VJ_UNROLL
            for (int j = 0; j < K; ++j) {
                if (j < cut) kept += w[j];
            }
            const float rescale = route_scale / (kept + VJ_TOPK_RENORM_EPS);
VJ_UNROLL
            for (int j = 0; j < K; ++j) {
                if (j < cut) w[j] *= rescale;
            }
        }
    }

VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        if (j < k_eff) {
            out_idx[j] = idx[j];
            out_w[j] = w[j];
        } else {
            out_idx[j] = -1;      // inactive tail slot
            out_w[j] = 0.0f;
        }
    }
    return k_eff;
}

template <int K>
VJ_HD int vj_router_weights(const int* win_idx, const float* win_raw, int top_k,
                            float route_scale, float top_p_threshold, int min_k,
                            int renorm_after_top_p, int* out_idx, float* out_w) {
    const int kk = (top_k < K) ? top_k : K;
    const float denom = vj_router_weight_denom<K>(win_raw, kk);
    float w[K];
    int idx[K];
VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        w[j] = j < kk ? vj_router_weight(win_raw[j], denom, route_scale) : 0.0f;
        idx[j] = j < kk ? win_idx[j] : -1;
    }
    return vj_router_finish_weights<K>(idx, w, kk, route_scale, top_p_threshold, min_k,
                                       renorm_after_top_p, out_idx, out_w);
}

// ---------------------------------------------------------------------------
// Cross-lane reduction, host (serial wave emulation) side.
//
// The device tree is in vj_router_sqrtsoftplus_topp.hip (6 x __shfl_xor steps). Here the
// same 6-step tree runs over an array of the 64 lanes' local winners. Identical result
// by vj_sel_combine's associativity/commutativity; the CPU harness additionally
// cross-checks it against a full 384-element sort.
// ---------------------------------------------------------------------------

VJ_HD VjSel vj_wave_tree_host(VjSel* lanes) {
    VjSel mine = lanes[0];
    for (int lane = 1; lane < VJ_ROUTER_WAVE; ++lane) mine = vj_sel_combine(mine, lanes[lane]);
    return mine;
}

#if !defined(__HIPCC__) || defined(VJ_ROUTER_HOST_EMULATION)

// Host emulation of one token's full router wave: the same control flow as the device
// body in vj_router_sqrtsoftplus_topp.hip, with the 64 lanes walked serially. Every
// arithmetic step below (lane scores, combine, retire, weights, sort, top-p) is the
// shared function the kernel calls, so a parity pass here validates the kernel's numerics.
template <int R, int K>
VJ_HD_NI int vj_router_wave_host(const float* __restrict__ logits,
                                 const float* __restrict__ bias,
                                 int n_experts, int top_k,
                                 float gate_temp, float route_scale,
                                 float top_p_threshold, int min_k, int renorm_after_top_p,
                                 int* out_idx, float* out_w) {
    float sel[VJ_ROUTER_WAVE][R];
    float raw[VJ_ROUTER_WAVE][R];
    int   gid[VJ_ROUTER_WAVE][R];

    for (int lane = 0; lane < VJ_ROUTER_WAVE; ++lane) {
        vj_router_lane_scores<R>(logits, bias, n_experts, lane, gate_temp,
                                 sel[lane], raw[lane], gid[lane]);
    }

    int   win_idx[K];
    float win_raw[K];
VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        win_idx[j] = -1;
        win_raw[j] = 0.0f;
    }

    const int kk = (top_k < K) ? top_k : K;
    bool live = true;
VJ_UNROLL
    for (int j = 0; j < K; ++j) {
        if (j < kk && live) {
            VjSel lanes[VJ_ROUTER_WAVE];
            for (int lane = 0; lane < VJ_ROUTER_WAVE; ++lane) {
                lanes[lane] = vj_router_lane_best<R>(sel[lane], raw[lane], gid[lane]);
            }
            const VjSel m = vj_wave_tree_host(lanes);
            win_idx[j] = m.idx;
            win_raw[j] = m.raw;
            if (m.idx < 0) {
                live = false;   // only if top_k > n_experts; host rejects that anyway
            } else {
                for (int lane = 0; lane < VJ_ROUTER_WAVE; ++lane) {
                    vj_router_retire<R>(sel[lane], gid[lane], m.idx);
                }
            }
        }
    }

    return vj_router_weights<K>(win_idx, win_raw, kk, route_scale, top_p_threshold, min_k,
                                renorm_after_top_p, out_idx, out_w);
}

#endif  // host emulation

#endif  // VJ_ROUTER_MATH_H
