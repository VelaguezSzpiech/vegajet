// SPDX-License-Identifier: AGPL-3.0-only
// Equation 3 -- low-rank differential GDN tree perturbation on gfx906.
//
// Three kernels share one launch shape (240 workgroups x 256 threads, the fully resident Vega 20 grid), one plan
// struct (ops/kernels/vj_vm_spec_ops_ref.hpp: VjGdnTreePlan) and one FP32 commit tape:
//
//   vj_gdn_tree_conv_kernel    tree conv1d pre-pass over the M candidate nodes. Taps come from the parent chain
//                              and, past the root, from the frozen ring C_0, which is only read.
//   vj_gdn_tree_verify_kernel  frozen-root differential verify: ONE streaming read of S_0 per value column that
//                              yields both p_m = S_0 k_m and y0_m = S_0 q_m, ZERO writes to S_0, and the FP32
//                              tape plus the per-node raw outputs as its only output.
//   vj_gdn_tree_commit_kernel  deferred commit of the accepted node a. Mode B (commit_mode 0) replays the tape
//                              chronologically with the sequential chain's own row step, so the committed state is
//                              bit-identical to the chain; Mode A (1) is the single-pass low-rank
//                              S_a = Gamma_{0->a} S_0 + sum_j Gamma_{j->a} u_j k_j^T. a == 0 returns before the
//                              first store: a 0-byte no-op that writes neither S nor C_0.
//
// Launch geometry (wave64 Split-V). lane = threadIdx.x & 63, wave = threadIdx.x >> 6, and a workgroup owns
// kColsPerWg = 16 value columns: column = col0 + wave * 4 + (lane >> 4), key rows = (lane & 15) * (dk / 16)
// .. + dk / 16. The key dimension is the 16-lane reduction axis and the value column is lane-major at two bits
// because a lane must keep its S slice in registers (dk / 16 = 8 VGPR at dk = 128) across the whole node loop:
// register-resident columns are what let the verify pass read S_0 exactly once. The work list
// (v-head, 16-column block) is strided over the grid, so a full nv = 32 / dv = 128 layer fills 256 of the 240
// workgroups while a narrow layer still submits the same fixed grid.
//
// The 128-key dot is the canonical reduction of vj_vm_spec_ops_ref.hpp (16 slices of dk / 16 contiguous rows,
// each summed left to right, then an XOR butterfly 8, 4, 2, 1). The kernel's butterfly is __shfl_xor over the
// 16 lanes of a column group, which produces that exact tree: 0 ULP parity needs one reduction order on both
// sides of the comparison, and this is the only split that fits the register budget.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_spec_ops_ref.hpp"

namespace {

using namespace vegajet;
using namespace vegajet::vmspec;

// 4-SGPR MUBUF resource with the wave-uniform base in SGPRs (MUBUF base pointers must not live in VGPRs), used
// for every streamed read: the S slices, the conv rows and the tape. No MUBUF ever targets LDS -- the LDS
// staging below is ordinary ds_write_b32 / ds_read_b32, which is what keeps vj_isa_scan's lds_dword count at 0.
__device__ __forceinline__ uint64_t uniform_u64(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_srd(uint64_t va) {
    const uint64_t u = uniform_u64(va);
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}

// Cache policy: the state slice is read once per column and never re-read (glc + slc, nontemporal stream); the
// conv rows and the tape records are multi-hit -- every column block of a head reads the same k / v row -- so
// they keep the L2 (glc only), which is the repo's streaming rule for 1-hit vs shared data.
__device__ __forceinline__ float4 mubuf_f32x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, 3));
}

__device__ __forceinline__ float4 mubuf_f32x4_c(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, 1));
}

__device__ __forceinline__ float mubuf_f32_c(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, 0u, 1));
}

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

template <typename T>
__device__ __forceinline__ GPtr<T> as_gptr(uint64_t va) {
    return reinterpret_cast<GPtr<T>>(va);
}

__device__ __forceinline__ float ld_f32(const float* p) {
    return __builtin_nontemporal_load(as_gptr<const float>(reinterpret_cast<uint64_t>(p)));
}

// The 16-lane half of the canonical reduction: XOR butterfly 8, 4, 2, 1 over the column group's lanes.
// The chain's own 64-lane reduction order (vj_universal_vm.hip wave_sum): xor 32, 16, 8, 4, 2, 1. The normalisation
// pass below uses it so the tree's q / k norms are the chain's, not merely equal to them.
__device__ __forceinline__ float wave_sum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ float butterfly16(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

// Everything one kernel needs, resolved once from the plan (all of it wave-uniform).
struct TreeCtx {
    const int32_t* pa;
    float* tape;
    float* conv;
    const float* alpha;
    const float* beta;
    const float* dt;
    const float* ssm;
    const float* raw;
    const float* ring_in;
    float* state;
    float* rec;
    float* out;
    float* ring_out;
    uint32_t M, nk, nv, dk, dv, cd, stride_in, a, mode;
    int32_t nb;        // GdnDesc row of node m is tree_row(m, nb); the engine publishes -1 (node m = token m-1)
    uint32_t flags;    // plan flags: 0 today, and tree_geom_ok refuses anything else
    float eps;         // GdnDesc::eps, the same epsilon the chain hands l2_inv
};

__device__ __forceinline__ TreeCtx tree_ctx(const VjGdnTreePlan* plan) {
    const vm::GdnDesc* d = reinterpret_cast<const vm::GdnDesc*>(plan->gdn);
    const vm::VjVmTreeDesc* t = reinterpret_cast<const vm::VjVmTreeDesc*>(plan->tree);
    TreeCtx c;
    c.pa = reinterpret_cast<const int32_t*>(uniform_u64(t->tree_pa_ptr));
    c.tape = reinterpret_cast<float*>(uniform_u64(t->gdn_tape_ptr));
    c.conv = reinterpret_cast<float*>(uniform_u64(plan->conv_tree));
    c.alpha = reinterpret_cast<const float*>(uniform_u64(d->alpha));
    c.beta = reinterpret_cast<const float*>(uniform_u64(d->beta));
    c.dt = reinterpret_cast<const float*>(uniform_u64(d->dt_bias));
    c.ssm = reinterpret_cast<const float*>(uniform_u64(d->a));
    c.state = reinterpret_cast<float*>(uniform_u64(d->state));
    c.out = reinterpret_cast<float*>(uniform_u64(d->out));
    c.raw = reinterpret_cast<const float*>(uniform_u64(plan->raw_in));
    c.ring_in = reinterpret_cast<const float*>(uniform_u64(plan->ring_in));
    c.rec = plan->rec_out ? reinterpret_cast<float*>(uniform_u64(plan->rec_out)) : nullptr;
    c.ring_out = plan->ring_out ? reinterpret_cast<float*>(uniform_u64(plan->ring_out)) : nullptr;
    c.M = t->batch_tokens;
    c.nk = d->nk;
    c.nv = d->nv;
    c.dk = d->dk;
    c.dv = d->dv;
    c.cd = plan->conv_dim;
    c.stride_in = plan->stride_in;
    c.a = t->commit_node_a;
    c.mode = t->commit_mode;
    c.nb = plan->node_bias;
    c.flags = plan->flags;
    c.eps = d->eps;
    return c;
}

// Geometry every kernel below relies on: the node cap, the parent table shape (pa[m] in [0, m-1], so a path
// walk always terminates at the frozen root), and dk in {64, 128} -- the two key widths the vector path
// instantiates (16 lanes x 4 or 8 rows). The host reference in vj_vm_spec_ops_ref.hpp takes any dk % 16 == 0.
__device__ __forceinline__ bool tree_geom_ok(const TreeCtx c) {
    if (!(c.M >= 1u && c.M <= kMaxNodes && c.nk >= 1u && c.nv >= 1u && c.dv >= 1u && c.dv <= kMaxGdnDim &&
          c.cd >= 2u * c.nk * c.dk + c.nv * c.dv)) return false;
    if (!(c.dk == 64u || c.dk == 128u)) return false;
    // Only the frames the engine publishes are accepted: node-indexed planes (0) or candidate-token rows (-1).
    // Anything else would index a row nobody allocated, which is exactly the out-of-bounds read this guard exists
    // to refuse. Unknown plan flags are refused too, so a future bit cannot be silently ignored.
    if (c.nb > 0 || c.nb < -1) return false;
    if (c.flags != 0u) return false;
    for (uint32_t m = 1; m <= c.M; ++m) {
        const int32_t p = c.pa[m];
        if (p < 0 || p >= static_cast<int32_t>(m)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// (1) Tree conv1d pre-pass. Channel-major over (node, channel); each thread owns one channel of one node, so the
// parent chain is walked per tap and C_0 is only read.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void conv_node_channel(const TreeCtx c, uint32_t m, uint32_t ch, const float* w,
                                                  uint32_t K) {
    float taps[kRingRows];
    const uint32_t dep = tree_depth(c.pa, m);
    for (uint32_t t = 0; t + 1u < K; ++t) {
        const uint32_t lag = K - 1u - t;
        if (lag <= dep) {
            const int32_t src = tree_ancestor(c.pa, m, lag);
            taps[t] = ld_f32(c.raw + static_cast<uint64_t>(tree_row(static_cast<int32_t>(src), c.nb)) * c.stride_in + ch);
        } else {
            // C_0 is conv-dim major ([conv_dim][K-1], oldest first inside a channel) because that is how the
            // engine's ring is packed and how the sequential conv kernel walks it. The row stride is 1 and the
            // channel stride is kRingRows.
            const uint64_t slot = kRingRows - (lag - dep);
            taps[t] = ld_f32(c.ring_in + static_cast<uint64_t>(ch) * kRingRows + slot);
        }
    }
    const float x = ld_f32(c.raw + static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), c.nb)) * c.stride_in + ch);
    as_gptr<float>(reinterpret_cast<uint64_t>(c.conv))[
        static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), c.nb)) * c.cd + ch] =
        vmmath::gdn_conv_channel(taps, w + ch * K, x, K);
}

// ---------------------------------------------------------------------------------------------------------------
// (2) Verify: one column group (16 lanes) of head h, value column col, SLICE key rows per lane.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t SLICE>
__device__ __forceinline__ void verify_column(const TreeCtx c, __amdgpu_buffer_rsrc_t rc, __amdgpu_buffer_rsrc_t rt,
                                              uint32_t h, uint32_t col, uint32_t row0, uint32_t rg, float* lds_l,
                                              float* lds_a, const float* sm_ell, float* sm_u, float* sm_o,
                                              uint32_t cwi) {
    const uint32_t dk = c.dk, dv = c.dv, hk = h % c.nk;
    const __amdgpu_buffer_rsrc_t rs = make_srd(reinterpret_cast<uint64_t>(c.state));

    // The single streaming read of S_0: this lane's SLICE key rows of its column, kept in registers for the whole
    // node loop so p_m and y0_m of every node come out of the same registers.
    float s[SLICE];
    const uint32_t s_byte = ((h * dv + col) * dk + row0) * 4u;
    #pragma unroll
    for (uint32_t i = 0; i < SLICE / 4u; ++i) {
        const float4 v = mubuf_f32x4_nt(rs, s_byte + i * 16u);
        s[4u * i] = v.x;
        s[4u * i + 1u] = v.y;
        s[4u * i + 2u] = v.z;
        s[4u * i + 3u] = v.w;
    }

    // Running offsets instead of a per-node record multiply: the tape and the output plane are indexed by one
    // float offset that advances by a constant, which is what keeps the node loop inside the VGPR budget.
    uint32_t toff = static_cast<uint32_t>(tape_record_off(h, 1u, c.M, dk, dv));
    const uint32_t tstep = tape_record_floats(dk, dv);
    // q sits nk * dk floats ahead of k in the conv row: one running offset plus a uniform delta.
    const uint32_t qdelta = c.nk * dk * 4u;
    uint32_t koff = (tree_row(1, c.nb) * c.cd + c.nk * dk + hk * dk + row0) * 4u;
    #pragma nounroll
    for (uint32_t m = 1; m <= c.M; ++m) {
        // The chain normalises q and k inside its delta kernel; when the caller hands us its raw conv rows the
        // same l2_inv must be applied here, or p_m / y0_m are scaled by |k| / |q|.
        float pk = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < SLICE / 4u; ++i) {
            const float4 kv = mubuf_f32x4_c(rc, koff + i * 16u);
            pk = fmaf(s[4u * i], kv.x, pk);
            pk = fmaf(s[4u * i + 1u], kv.y, pk);
            pk = fmaf(s[4u * i + 2u], kv.z, pk);
            pk = fmaf(s[4u * i + 3u], kv.w, pk);
        }
        pk = butterfly16(pk);   // p_m = S_0 k_m
        float pq = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < SLICE / 4u; ++i) {
            const float4 qv = mubuf_f32x4_c(rc, koff - qdelta + i * 16u);
            pq = fmaf(s[4u * i], qv.x, pq);
            pq = fmaf(s[4u * i + 1u], qv.y, pq);
            pq = fmaf(s[4u * i + 2u], qv.z, pq);
            pq = fmaf(s[4u * i + 3u], qv.w, pq);
        }
        pq = butterfly16(pq);   // y0_m = S_0 q_m

        const float bm = mubuf_f32_c(rt, (toff + kTapeBeta) * 4u);   // the tape already holds sigmoid(beta)
        const float ell_m = sm_ell[m];
        const float g0 = gdn_gamma(ell_m, 0.0f);
        const uint32_t dep = tree_depth(c.pa, m);
        float lsum = 0.0f, asum = 0.0f;
        #pragma nounroll
        for (uint32_t t = dep + 1u; t-- > 1u;) {   // strict ancestors, lag dep..1
            const int32_t q = tree_ancestor(c.pa, m, t);
            const float uq = sm_u[q * kColsPerWg + cwi];
            lsum = fmaf(lds_l[m * kNodePlane + q], uq, lsum);
            asum = fmaf(lds_a[m * kNodePlane + q], uq, asum);
        }
        const float vm = mubuf_f32_c(rt, (toff + tape_v_off(dk) + col) * 4u);
        const float um = bm * (vm - g0 * pk) - lsum;
        const float om = g0 * pq + lds_a[m * kNodePlane + m] * um + asum;
        sm_u[m * kColsPerWg + cwi] = um;
        sm_o[m * kColsPerWg + cwi] = om;
        toff += tstep;
        koff += c.cd * 4u;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// (3) Commit one column group of head h: Mode B replays the accepted path, Mode A applies the low-rank form.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t SLICE>
__device__ __forceinline__ void commit_column(const TreeCtx c, uint32_t h, uint32_t col, uint32_t row0,
                                              uint32_t rg, const uint32_t* sm_path, uint32_t np) {
    const uint32_t dk = c.dk, dv = c.dv, hk = h % c.nk;
    const __amdgpu_buffer_rsrc_t rs = make_srd(reinterpret_cast<uint64_t>(c.state));
    const __amdgpu_buffer_rsrc_t rc = make_srd(reinterpret_cast<uint64_t>(c.conv));
    const __amdgpu_buffer_rsrc_t rt = make_srd(reinterpret_cast<uint64_t>(c.tape));
    float s[SLICE];
    const uint32_t s_byte = ((h * dv + col) * dk + row0) * 4u;
    #pragma unroll
    for (uint32_t i = 0; i < SLICE / 4u; ++i) {
        const float4 v = mubuf_f32x4_nt(rs, s_byte + i * 16u);
        s[4u * i] = v.x;
        s[4u * i + 1u] = v.y;
        s[4u * i + 2u] = v.z;
        s[4u * i + 3u] = v.w;
    }

    const float dt_bias = c.dt[h], ssm_a = c.ssm[h];
    if (c.mode == 0u) {
        #pragma nounroll
        for (uint32_t e = 0; e < np; ++e) {
            const uint32_t m = sm_path[e];
            const uint64_t roff = tape_record_off(h, m, c.M, dk, dv);
            const float g = gdn_decay(mubuf_f32_c(rt, static_cast<uint32_t>((roff + kTapeAlpha) * 4u)), dt_bias,
                                      ssm_a);
            const float b = mubuf_f32_c(rt, static_cast<uint32_t>((roff + kTapeBeta) * 4u));
            const float v = mubuf_f32_c(rt, static_cast<uint32_t>((roff + tape_v_off(dk) + col) * 4u));
            const uint32_t k_byte = (roff + tape_k_off() + row0) * 4u;
            float kreg[SLICE];
            float pred = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < SLICE; ++i) s[i] = s[i] * g;   // row scale first, as the chain does
            #pragma unroll
            for (uint32_t i = 0; i < SLICE / 4u; ++i) {
                const float4 kv = mubuf_f32x4_c(rt, k_byte + i * 16u);
                kreg[4u * i] = kv.x;
                kreg[4u * i + 1u] = kv.y;
                kreg[4u * i + 2u] = kv.z;
                kreg[4u * i + 3u] = kv.w;
            }
            #pragma unroll
            for (uint32_t i = 0; i < SLICE; ++i) pred = fmaf(s[i], kreg[i], pred);
            pred = butterfly16(pred);
            const float delta = b * (v - pred);
            #pragma unroll
            for (uint32_t i = 0; i < SLICE; ++i) s[i] = s[i] + kreg[i] * delta;
        }
    } else {
        const uint64_t roff_a = tape_record_off(h, c.a, c.M, dk, dv);
        const float ell_a = mubuf_f32_c(rt, static_cast<uint32_t>((roff_a + kTapeEll) * 4u));
        const float g0 = gdn_gamma(ell_a, 0.0f);
        #pragma unroll
        for (uint32_t i = 0; i < SLICE; ++i) s[i] = g0 * s[i];
        #pragma nounroll
        for (uint32_t e = 0; e < np; ++e) {
            const uint32_t m = sm_path[e];
            const uint64_t roff = tape_record_off(h, m, c.M, dk, dv);
            const float ell_m = mubuf_f32_c(rt, static_cast<uint32_t>((roff + kTapeEll) * 4u));
            const float um = mubuf_f32_c(rt, static_cast<uint32_t>((roff + tape_u_off(dk, dv) + col) * 4u));
            const float gu = gdn_gamma(ell_a, ell_m) * um;
            const uint32_t k_byte = (roff + tape_k_off() + row0) * 4u;
            #pragma unroll
            for (uint32_t i = 0; i < SLICE / 4u; ++i) {
                const float4 kv = mubuf_f32x4_c(rt, k_byte + i * 16u);
                s[4u * i] = fmaf(gu, kv.x, s[4u * i]);
                s[4u * i + 1u] = fmaf(gu, kv.y, s[4u * i + 1u]);
                s[4u * i + 2u] = fmaf(gu, kv.z, s[4u * i + 2u]);
                s[4u * i + 3u] = fmaf(gu, kv.w, s[4u * i + 3u]);
            }
        }
    }

    // One write of S, then the accepted node's output <S_a, q_a> out of the same registers.
    const uint64_t s_base = reinterpret_cast<uint64_t>(c.state + (static_cast<uint64_t>(h) * dv + col) * dk + row0);
    GPtr<float4> sw = as_gptr<float4>(s_base);
    #pragma unroll
    for (uint32_t i = 0; i < SLICE / 4u; ++i) {
        sw[i] = make_float4(s[4u * i], s[4u * i + 1u], s[4u * i + 2u], s[4u * i + 3u]);
    }
    const uint32_t q_byte = (tree_row(static_cast<int32_t>(c.a), c.nb) * c.cd + hk * dk + row0) * 4u;
    float o = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < SLICE / 4u; ++i) {
        const float4 qv = mubuf_f32x4_c(rc, q_byte + i * 16u);
        o = fmaf(s[4u * i], qv.x, o);
        o = fmaf(s[4u * i + 1u], qv.y, o);
        o = fmaf(s[4u * i + 2u], qv.z, o);
        o = fmaf(s[4u * i + 3u], qv.w, o);
    }
    o = butterfly16(o);
    if (rg == 0u && c.out) c.out[static_cast<uint64_t>(h) * dv + col] = o;
}

}  // namespace

// (0) Normalisation pass. Seeds the tree's own conv plane from the sequential path's conv rows: q and k divided by
// the chain's own 1/sqrt(<x,x> + eps), v copied through. One wave per row, lane owning row elements lane and
// lane + 64. GdnDesc::conv itself is never written -- the chain still reads its raw rows afterwards.
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_gdn_tree_norm_kernel(const VjGdnTreePlan* __restrict__ plan) {
    const vm::GdnDesc* d = reinterpret_cast<const vm::GdnDesc*>(uniform_u64(plan->gdn));
    const vm::VjVmTreeDesc* t = reinterpret_cast<const vm::VjVmTreeDesc*>(uniform_u64(plan->tree));
    if (plan->flags != 0u || plan->conv_tree == 0u || t->tree_pa_ptr == 0u) return;
    const uint32_t M = t->batch_tokens, nk = d->nk, nv = d->nv, dk = d->dk, dv = d->dv, cd = plan->conv_dim;
    const int32_t nb = plan->node_bias;
    if (M < 1u || M > kMaxNodes || nk < 1u || nv < 1u || dv < 1u || dv > kMaxGdnDim) return;
    if (!(dk == 64u || dk == 128u) || cd < 2u * nk * dk + nv * dv || nb > 0 || nb < -1) return;
    const __amdgpu_buffer_rsrc_t rs = make_srd(uniform_u64(d->conv));
    float* dst = reinterpret_cast<float*>(uniform_u64(plan->conv_tree));
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6u;
    const uint32_t per_node = 2u * nk + nv;   // q rows, k rows, v rows
    const uint64_t items = static_cast<uint64_t>(M) * per_node;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * 4u;
    for (uint64_t it = static_cast<uint64_t>(blockIdx.x) * 4u + wave; it < items; it += step) {
        const uint32_t m = static_cast<uint32_t>(it / per_node) + 1u;
        const uint32_t r = static_cast<uint32_t>(it - static_cast<uint64_t>(m - 1u) * per_node);
        const uint64_t row_off = static_cast<uint64_t>(tree_row(static_cast<int32_t>(m), nb)) * cd;
        uint64_t off;
        uint32_t width;
        bool norm;
        if (r < nk) {   // q of kv-head r
            off = row_off + static_cast<uint64_t>(r) * dk;
            width = dk;
            norm = true;
        } else if (r < 2u * nk) {   // k of kv-head r - nk
            off = row_off + static_cast<uint64_t>(nk) * dk + static_cast<uint64_t>(r - nk) * dk;
            width = dk;
            norm = true;
        } else {   // v of v-head r - 2 nk: copied verbatim
            off = row_off + 2ull * nk * dk + static_cast<uint64_t>(r - 2u * nk) * dv;
            width = dv;
            norm = false;
        }
        const bool v0 = lane < width, v1 = (lane + 64u) < width;
        float a = v0 ? mubuf_f32_c(rs, static_cast<uint32_t>(off + lane) * 4u) : 0.0f;
        float b = v1 ? mubuf_f32_c(rs, static_cast<uint32_t>(off + lane + 64u) * 4u) : 0.0f;
        if (norm) {
            const float inv = vmmath::l2_inv(wave_sum64(fmaf(a, a, b * b)), d->eps);
            a *= inv;
            b *= inv;
        }
        if (v0) dst[off + lane] = a;
        if (v1) dst[off + lane + 64u] = b;
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_gdn_tree_conv_kernel(const VjGdnTreePlan* __restrict__ plan) {
    const TreeCtx c = tree_ctx(plan);
    const uint32_t K = plan->conv_k;
    if (!tree_geom_ok(c) || K < 1u || K - 1u > kRingRows || c.ring_in == nullptr) return;
    const float* w = reinterpret_cast<const float*>(plan->conv_w);
    const uint64_t items = static_cast<uint64_t>(c.M) * c.cd;
    const uint64_t step = static_cast<uint64_t>(kThreads) * gridDim.x;
    for (uint64_t it = static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x; it < items; it += step) {
        const uint32_t m = static_cast<uint32_t>(it / c.cd) + 1u;
        conv_node_channel(c, m, static_cast<uint32_t>(it % c.cd), w, K);
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_gdn_tree_verify_kernel(const VjGdnTreePlan* __restrict__ plan) {
    const TreeCtx c = tree_ctx(plan);
    if (!tree_geom_ok(c) || c.pa == nullptr || c.tape == nullptr || c.conv == nullptr) return;
    const uint32_t blocks = (c.dv + kColsPerWg - 1u) / kColsPerWg;
    const uint32_t units = c.nv * blocks;
    const uint32_t tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t cg = lane >> 4u, rg = lane & 15u;
    const uint32_t slice = c.dk / kLaneGroups;

    // L (already scaled by beta_m) and A for every (m, ancestor) pair, the path log-decays, and u_tilde / the raw
    // outputs per (node, column): 4.5 KiB of LDS, all scalar ds_write_b32 (no MUBUF-to-LDS anywhere).
    __shared__ float sm_la[2u * kNodePlane * kNodePlane];
    __shared__ float sm_ell[kNodePlane];
    __shared__ float sm_u[kNodePlane * kColsPerWg];
    __shared__ float sm_o[kNodePlane * kColsPerWg];

    // Every base is wave-uniform: one SRD per plane, hoisted out of the work loop so the addresses below are
    // an SGPR base plus a per-lane byte offset and never cost a VGPR pair.
    const __amdgpu_buffer_rsrc_t rc = make_srd(reinterpret_cast<uint64_t>(c.conv));
    const __amdgpu_buffer_rsrc_t ra = make_srd(reinterpret_cast<uint64_t>(c.alpha));
    const __amdgpu_buffer_rsrc_t rb = make_srd(reinterpret_cast<uint64_t>(c.beta));
    const __amdgpu_buffer_rsrc_t rt = make_srd(reinterpret_cast<uint64_t>(c.tape));
    const uint32_t tstep = tape_record_floats(c.dk, c.dv);
    for (uint32_t u = blockIdx.x; u < units; u += gridDim.x) {
        const uint32_t h = u / blocks, c0 = (u - h * blocks) * kColsPerWg;
        const uint32_t cwi = wave * 4u + cg;
        const uint32_t col = c0 + cwi;
        const uint32_t hk = h % c.nk;
        const float decay_bias = c.dt[h], decay_a = c.ssm[h];
        float* lds_l = sm_la;
        float* lds_a = sm_la + kNodePlane * kNodePlane;

        // ell_m = ell_pa(m) + g_m with ell_0 = 0. Every thread walks the same chain and stores the same words:
        // the values are identical, so the duplicate writes need no barrier before the reads below.
        sm_ell[0] = 0.0f;
        for (uint32_t m = 1; m <= c.M; ++m) {
            const int32_t p = c.pa[m];
            const float am = mubuf_f32_c(ra,
                (tree_row(static_cast<int32_t>(m), c.nb) * c.nv + h) * 4u);
            sm_ell[m] = sm_ell[p] + gdn_log_decay(am, decay_bias, decay_a);
        }


        // Pair dots: one lane group per (m, ancestor-or-self) pair, the group's 16 lanes summing the slices.
        uint32_t npairs = 0;
        for (uint32_t m = 1; m <= c.M; ++m) npairs += tree_depth(c.pa, m) + 1u;
        for (uint32_t p = tid >> 4u; p < npairs; p += 16u) {
            uint32_t m = 1, lag = 0, acc = 0;
            for (; m <= c.M; ++m) {
                const uint32_t cnt = tree_depth(c.pa, m) + 1u;
                if (p < acc + cnt) {
                    lag = p - acc;
                    break;
                }
                acc += cnt;
            }
            const int32_t q = tree_ancestor(c.pa, m, lag);
            const uint32_t km_byte = (tree_row(static_cast<int32_t>(m), c.nb) * c.cd + c.nk * c.dk + hk * c.dk +
                                      rg * slice) * 4u;
            const uint32_t kq_byte = (tree_row(q, c.nb) * c.cd + c.nk * c.dk + hk * c.dk + rg * slice) * 4u;
            const uint32_t qm_byte = (tree_row(static_cast<int32_t>(m), c.nb) * c.cd + hk * c.dk + rg * slice) * 4u;
            float kk = 0.0f, kqf = 0.0f;
            for (uint32_t i = 0; i < slice / 4u; ++i) {
                const float4 km = mubuf_f32x4_c(rc, km_byte + i * 16u);
                const float4 kq = mubuf_f32x4_c(rc, kq_byte + i * 16u);
                const float4 qm = mubuf_f32x4_c(rc, qm_byte + i * 16u);
                kk = fmaf(kq.x, km.x, kk);
                kqf = fmaf(kq.x, qm.x, kqf);
                kk = fmaf(kq.y, km.y, kk);
                kqf = fmaf(kq.y, qm.y, kqf);
                kk = fmaf(kq.z, km.z, kk);
                kqf = fmaf(kq.z, qm.z, kqf);
                kk = fmaf(kq.w, km.w, kk);
                kqf = fmaf(kq.w, qm.w, kqf);
            }
            kk = butterfly16(kk);
            kqf = butterfly16(kqf);
            if (rg == 0u) {
                const float gq = gdn_gamma(sm_ell[m], sm_ell[q]);
                const float bm = vmmath::sigmoid(
                    mubuf_f32_c(rb, (tree_row(static_cast<int32_t>(m), c.nb) * c.nv + h) * 4u));
                lds_l[m * kNodePlane + q] = (q == static_cast<int32_t>(m)) ? 0.0f : bm * gq * kk;
                lds_a[m * kNodePlane + q] = gq * kqf;
            }
        }
        __syncthreads();   // L / A visible to every column group

        if (col < c.dv) {
            const uint32_t row0 = rg * slice;
            if (slice == 8u) {
                verify_column<8>(c, rc, rt, h, col, row0, rg, lds_l, lds_a, sm_ell, sm_u, sm_o, cwi);
            } else {
                verify_column<4>(c, rc, rt, h, col, row0, rg, lds_l, lds_a, sm_ell, sm_u, sm_o, cwi);
            }
        }

        // Flush this block's u_tilde and raw outputs: one lane per column, one store per (node, column), after the
        // node loop so the loop itself carries no output pointer.
        __syncthreads();
        if (tid < kColsPerWg && c0 + tid < c.dv) {
            const uint32_t cc = c0 + tid;
            uint32_t foff = static_cast<uint32_t>(tape_record_off(h, 1u, c.M, c.dk, c.dv));
            uint32_t rf = static_cast<uint32_t>(h) * c.dv + cc;
            for (uint32_t m = 1; m <= c.M; ++m, foff += tstep, rf += c.nv * c.dv) {
                c.tape[foff + tape_u_off(c.dk, c.dv) + cc] = sm_u[m * kColsPerWg + tid];
                if (c.rec) c.rec[rf] = sm_o[m * kColsPerWg + tid];
            }
        }

        // The tape's per-node scalars and k / v rows are head-wide, so the first column block of the head
        // writes them (node 0 stays untouched: it is the frozen root). One byte offset per node, advanced by
        // the record stride, so the loop carries no per-node multiply.
        if (c0 == 0u) {
            const uint32_t rec_bytes = tape_record_floats(c.dk, c.dv) * 4u;
            const uint32_t row_bytes = c.cd * 4u;
            uint32_t toff = static_cast<uint32_t>(tape_record_off(h, 1u, c.M, c.dk, c.dv) * 4u);
            uint32_t koff = (tree_row(1, c.nb) * c.cd + c.nk * c.dk + hk * c.dk) * 4u;
            uint32_t voff = (tree_row(1, c.nb) * c.cd + 2u * c.nk * c.dk + h * c.dv) * 4u;
            GPtr<float> tape = as_gptr<float>(reinterpret_cast<uint64_t>(c.tape));
            for (uint32_t m = 1; m <= c.M; ++m, toff += rec_bytes, koff += row_bytes, voff += row_bytes) {
                if (tid < c.dk) {
                    // conv_tree already holds the normalised k the chain's row step multiplies by, never the raw
                    // conv value: Mode B replays from this tape alone, so anything else breaks rollback.
                    tape[(toff >> 2) + tape_k_off() + tid] = mubuf_f32_c(rc, koff + tid * 4u);
                } else if (tid - c.dk < c.dv) {
                    tape[(toff >> 2) + tape_v_off(c.dk) + (tid - c.dk)] = mubuf_f32_c(rc, voff + (tid - c.dk) * 4u);
                }
                if (tid == 0u) {
                    float* r = c.tape + (toff >> 2);
                    r[kTapeAlpha] = mubuf_f32_c(
                        ra, (tree_row(static_cast<int32_t>(m), c.nb) * c.nv + h) * 4u);
                    r[kTapeBeta] = vmmath::sigmoid(mubuf_f32_c(
                        rb, (tree_row(static_cast<int32_t>(m), c.nb) * c.nv + h) * 4u));
                    r[kTapeEll] = sm_ell[m];
                    r[kTapeEll + 1u] = 0.0f;
                }
            }
        }
        __syncthreads();   // sm_ell / sm_u reused by the next work item
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_gdn_tree_commit_kernel(const VjGdnTreePlan* __restrict__ plan) {
    const TreeCtx c = tree_ctx(plan);
    if (!tree_geom_ok(c) || c.pa == nullptr || c.tape == nullptr || c.conv == nullptr) return;
    if (c.a == 0u) return;                    // reject everything: 0-byte no-op, no S and no C_0 write
    if (c.a > c.M || c.mode > 1u) return;
    const uint32_t blocks = (c.dv + kColsPerWg - 1u) / kColsPerWg;
    const uint32_t units = c.nv * blocks;
    const uint32_t tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t cg = lane >> 4u, rg = lane & 15u;
    const uint32_t slice = c.dk / kLaneGroups;

    __shared__ uint32_t sm_path[kNodePlane];

    // Accepted path in chronological order. Every thread walks the parent chain itself and writes the same words.
    uint32_t np = 0;
    for (int32_t n = static_cast<int32_t>(c.a); n != 0; n = c.pa[n]) ++np;
    {
        uint32_t e = np;
        for (int32_t n = static_cast<int32_t>(c.a); n != 0; n = c.pa[n]) sm_path[--e] = static_cast<uint32_t>(n);
    }

    for (uint32_t u = blockIdx.x; u < units; u += gridDim.x) {
        const uint32_t h = u / blocks, c0 = (u - h * blocks) * kColsPerWg;
        const uint32_t col = c0 + wave * 4u + cg;
        if (col < c.dv) {
            const uint32_t row0 = rg * slice;
            if (slice == 8u) {
                commit_column<8>(c, h, col, row0, rg, sm_path, np);
            } else if (slice == 4u) {
                commit_column<4>(c, h, col, row0, rg, sm_path, np);
            }
        }
    }

    // The conv ring of the accepted path: the three newest raw projections become the pre-history C_a. One
    // workgroup advances it, each thread reading its own channel's old rows before writing the new ones, so an
    // in-place ring (ring_out == ring_in) is safe.
    if (blockIdx.x == 0u && c.ring_out != nullptr && c.ring_in != nullptr) {
        const int32_t p1 = c.pa[c.a];
        const int32_t p2 = (p1 != 0) ? c.pa[p1] : 0;
        for (uint32_t ch = tid; ch < c.cd; ch += kThreads) {
            // C_0 and C_a are conv-dim major: channel ch owns the three consecutive slots ch*kRingRows + 0..2.
            const uint64_t rb0 = static_cast<uint64_t>(ch) * kRingRows;
            const float old1 = ld_f32(c.ring_in + rb0 + 1u);
            const float old2 = ld_f32(c.ring_in + rb0 + 2u);
            const float r0 = (p2 != 0)
                                 ? ld_f32(c.raw + static_cast<uint64_t>(tree_row(p2, c.nb)) * c.stride_in + ch)
                                 : old1;
            const float r1 = (p1 != 0)
                                 ? ld_f32(c.raw + static_cast<uint64_t>(tree_row(p1, c.nb)) * c.stride_in + ch)
                                 : old2;
            const float r2 = ld_f32(c.raw + static_cast<uint64_t>(tree_row(static_cast<int32_t>(c.a), c.nb)) *
                                                             c.stride_in + ch);
            GPtr<float> ring = as_gptr<float>(reinterpret_cast<uint64_t>(c.ring_out));
            ring[rb0] = r0;
            ring[rb0 + 1u] = r1;
            ring[rb0 + 2u] = r2;
        }
    }
}
