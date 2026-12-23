// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_pre_fused -- the DS41 mHC "pre" half of one hyper-connection site in ONE launch.
//
// Replaces, for one hc site (attn or ffn):
//     launch A  { HcNorm(rsqrt over the whole flattened 4 x dim stream) , GemvF32 hc_*_fn (24 x 4*dim) }
//     launch B  { vj_ds41_hc_split_sinkhorn }   -- HcActScale duty: pre / post / comb from the 24 mixes
//     launch C  { vj_ds41_hc_pre            }   -- the 4-stream -> 1-stream collapse
//     (+ on the kv-ring path a standalone vj_ds41_f32_to_bf16 for the window row: see vj_mla_kv_ring_f32in.hip)
// with a single launch that also emits the RMSNorm (rms_norm_eps = 1e-20) and the Q8_1 / bf16 / fp32
// activation image the next launch consumes.
//
// Reference (inference/model.py Block.hc_mixes / hc_pre and kernel.py hc_split_sinkhorn_kernel):
//   rsqrt  = rsqrt(mean(x^2 over hc*dim) + norm_eps)                eps = 1e-20 for DS41; fp32 safe: 1/sqrt(1e-20)=1e10
//   mixes  = hc_fn @ x_flat * rsqrt                                 [24] fp32, then
//   pre[j] = sigmoid(mixes[j]      * scale[0] + base[j]) + hc_eps   \  exactly vj_ds41_hc_math.hpp
//   post[j]= 2*sigmoid(mixes[j+hc] * scale[1] + base[j+hc])         | hc_split_sinkhorn (20 Sinkhorn sweeps)
//   comb   = softmax_k(...) + hc_eps, then row/column normalisation  /
//   y[d]   = sum_k pre_in[k] * x[k][d]                              hc_pre. `pre_in` is the coefficient set the
//                                                                   PREVIOUS hc site produced: model.py threads
//                                                                   attn_pre into this block's ffn collapse and
//                                                                   ffn_pre into the next block's attn collapse, so
//                                                                   the ordering is the caller's, never inferred here.
//   xn[d]  = y[d] * rsqrt(mean(y^2) + norm_eps) * norm_w[d]         RMSNorm
//   out    = Q8_1 (canonical 36 B block) | int8+fp32 scales | bf16 | fp32                     (flags)
//
// Decode geometry (n == 1, status word present):
//   * grid = 25 workgroups, one wave across 25 CUs (the 240-WG split-K grid serialised 240 global atomics and
//     re-read x 24 times). 24 workgroups own one hc_fn row each: each streams its row + x with 16-byte vector
//     loads and accumulates both the raw dot and the x^2 sum (HcNorm) in the same pass. Their raw dots land in
//     the 24 pre/post/comb output slots; the last arriving row workgroup turns its own x^2 sum into the HcNorm
//     rsqrt, fuses Sinkhorn-20, and overwrites those slots with the final coefficients.
//   * workgroup 24 is the collapse lane: hc_pre reads pre_in from the PREVIOUS site (ready at launch, no
//     dependency on this site's mixes), stages y in 20 KiB LDS, runs RMSNorm and emits the quant image
//     concurrently with the mix GEMVs. It never waits on the 24-entry arrival barrier.
//   * n > 1 / status == 0 / kSkipMixes keep the self-contained one-workgroup-per-token path.
//
// ABI: `VjDs41HcPreArgs` by value (constant kernarg segment; nothing is copied to a local, so private_segment = 0).
// Precondition (validated by the host packer): dim <= kMaxDim, dim % 32 == 0.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_ds41_fused_math.hpp"
#include "vj_ds41_hc_math.hpp"

// The 4-stream residual of one token is staged in LDS for the RMSNorm pass: DS41 dim = 5120 -> 20 KiB of the 64 KiB
// LDS budget (no LDS-direct MUBUF anywhere, so vj_isa_scan's lds_dword stays 0).
#define VJ_HC_PRE_MAX_DIM 5120u

namespace {

enum : uint32_t {
    kOutF32 = 1u << 0,    // normalised activation as fp32              (y)
    kOutBf16 = 1u << 1,   // ... as bf16                                (ybf16)
    kOutQ8 = 1u << 2,     // ... as int8 codes + fp32 scale per 32      (yq8 / yq8s)
    kOutQ8_1 = 1u << 3,   // ... as canonical Q8_1 blocks (36 B / 32)   (yq1)
    kSkipMixes = 1u << 4, // A/B: reuse pre_in, do not recompute the sinkhorn coefficients
    // Decode grid layout: [0 .. kMix-1] one hc_fn row per WG, [kMix] the concurrent hc_pre/RMSNorm/quant lane.
    kDecodeBlocks = vjf::kMix + 1u
};

__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x201F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x101F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x081F)));
    return fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x041F)));
}

__device__ __forceinline__ float warp32_sum(float x) {
    for (uint32_t s = 16u; s >= 1u; s >>= 1u) x += __shfl_xor(x, static_cast<int>(s), 32);
    return x;
}

// Vector float4 load through an address-space-1 pointer. kGlc uses the same global_load_dwordx4 glc slc path as
// vjf::ld4_f32<true> (one 16 B request per lane); read-only operands use the plain global_load_dwordx4.
template <bool kGlc>
__device__ __forceinline__ float4 ld_f4(VJGC<float> p) {
    using U4 = uint32_t __attribute__((ext_vector_type(4)));
    if (kGlc) {
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(reinterpret_cast<uint64_t>(p)));
        return __builtin_bit_cast(float4, w);
    }
    const U4 w = *reinterpret_cast<VJGC<U4>>(p);
    return __builtin_bit_cast(float4, w);
}

struct VjQ8_1Block {
    int8_t qs[32];
    uint16_t d;
    uint16_t s;
};
static_assert(sizeof(VjQ8_1Block) == 36u, "canonical Q8_1 block");

struct VjDs41HcPreArgs {
    uint64_t x;         // [n][4][dim] fp32, the 4-stream residual (read only)
    uint64_t hc_fn;     // [24][4*dim] fp32, row major (row r = mixes row r)
    uint64_t hc_scale;  // [3] fp32
    uint64_t hc_base;   // [24] fp32
    uint64_t pre_in;    // [n][4] fp32, coefficients produced by the previous hc site
    uint64_t norm_w;    // [dim] fp32 (0 = skip the gamma)
    uint64_t pre;       // [n][4]  fp32 out (also the 24 raw-dot slots before the winner overwrites them)
    uint64_t post;      // [n][4]  fp32 out
    uint64_t comb;      // [n][16] fp32 out
    uint64_t y;         // [n][dim] fp32 out   (kOutF32)
    uint64_t ybf16;     // [n][dim] bf16 out   (kOutBf16)
    uint64_t yq8;       // [n][dim] int8 out   (kOutQ8)
    uint64_t yq8s;      // [n][dim/32] fp32    (kOutQ8)
    uint64_t yq1;       // [n][dim/32] Q8_1    (kOutQ8_1)
    uint64_t status;    // optional u32 error word (atomicOr errors / arrival counter on the valid path)
    uint32_t n;         // tokens (== gridDim.x in single mode)
    uint32_t dim;       // 5120
    uint32_t iters;     // hc_sinkhorn_iters (20)
    uint32_t flags;
    float hc_eps;       // 1e-6
    float norm_eps;     // 1e-20
};
// 15 pointers + 6 x u32 = 144 B (8 B aligned, no tail padding).
static_assert(sizeof(VjDs41HcPreArgs) == 15u * 8u + 6u * 4u, "kernarg image = 144 B");

}  // namespace

#ifdef VJ_DSPARK_V4_LOOKUP
__device__ __forceinline__ void vj_dspark_lookup_pre(vjdsparkv4::Lookup pair) {
    const auto a = vjdsparkv4::record<VjDs41HcPreArgs>(pair.pre.table,blockIdx.y);
    const auto e = vjdsparkv4::record<vegajet::vm::VjVmOpDesc>(pair.embed.table,blockIdx.y);
    // Draft-only lookup broadcasts the same embedding to four streams.
    // No mix WG reads the newly materialized residual in this dispatch.
    const unsigned id = e.ptr3 ? vjgc<unsigned>(e.ptr1)[0] : unsigned(e.ptr4);
    const auto embed = vjgc<float>(e.ptr0) + (id < e.aux0 ? id*e.cols : 0u);
    auto v4_load_x = [&](unsigned off) {
        return id < e.aux0 ? ld_f4<true>(embed + off%a.dim) : float4{};
    };
    if (gridDim.x != 25u || a.n != 1u || !a.status) return;
#elif defined(VJ_DSPARK_BATCH)
extern "C" __global__ __launch_bounds__(vjf::kThreads, 5) void vj_ds41_hc_pre_fused_batch(DraftBatch batch) {
    const auto a = batch.get<VjDs41HcPreArgs>(blockIdx.y);
    if (gridDim.x != 25u || a.n != 1u || !a.status) return;
#elif defined(VJ_HC_VERIFY_ROWS)
// Keep the 25-WG decode reduction tree. Each y slice owns both its output
// scratch and an independent zero-initialized, self-resetting arrival word.
extern "C" __global__ __launch_bounds__(vjf::kThreads, 5) void vj_ds41_verify_hc_pre(VjDs41HcPreArgs a) {
    if (gridDim.x != 25u || a.n != 1u || !a.status) return;
    vjf::hc_verify_row(a, blockIdx.y);
#else
extern "C" __global__ __launch_bounds__(vjf::kThreads) void vj_ds41_hc_pre_fused(const VjDs41HcPreArgs a) {
#endif
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t dim = a.dim, hcdim = vjf::kHc * dim, nf4 = hcdim >> 2;
    if (a.n == 0u || dim == 0u || dim > VJ_HC_PRE_MAX_DIM || (dim & 31u) != 0u || hcdim == 0u) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), 1u);
        return;
    }

#ifndef VJ_HC_VERIFY_ROWS
    __shared__ __attribute__((aligned(16))) float s_y[VJ_HC_PRE_MAX_DIM];
#endif
    __shared__ float s_mix[vjf::kMix];
    __shared__ float s_pre[vjf::kHc];
    __shared__ float s_post[vjf::kHc];
    __shared__ float s_comb[vjf::kHc * vjf::kHc];
    __shared__ float s_red[8];
    __shared__ float s_x2red[8];
    __shared__ float s_inv[1];
    __shared__ uint32_t s_won;

    const bool skip_mix = (a.flags & kSkipMixes) != 0u;
    const bool single = (uint32_t(gridDim.x) == a.n);
    if (!single && (a.status == 0ull || skip_mix || a.n != 1u)) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), 1u);
        return;
    }

    bool do_sinkhorn = false;
    bool multi_winner = false;
    uint32_t tfin = 0u;

    if (single) {
        const uint32_t t = blockIdx.x;
        if (t >= a.n) return;
        tfin = t;
        if (!skip_mix) {
            // Self-contained mixes: 8 conceptual warps x 3 rows each, canonical 32-lane x 4-way dot.
            VJGC<float> xp = vjgc<float>(a.x);
            VJGC<float> wp = vjgc<float>(a.hc_fn);
            const size_t tok_off = static_cast<size_t>(t) * hcdim;
            const size_t row_stride = hcdim;
            for (uint32_t rr = 0u; rr < 3u; ++rr) {
                const uint32_t r = wave * 3u + rr;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const size_t woff = static_cast<size_t>(r) * row_stride;
                for (uint32_t idx = lane; idx < nf4; idx += 32u) {
                    const size_t off = static_cast<size_t>(idx) * 4u;
                    const float4 xf = ld_f4<true>(xp + tok_off + off);
                    const float4 wf = ld_f4<false>(wp + woff + off);
                    a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
                    a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
                }
                const float part = warp32_sum((a0 + a1) + (a2 + a3));
                if (lane == 0u) s_mix[r] = part;
            }
            __syncthreads();

            // HcNorm: sum of squares over the whole flattened hc*dim stream (vectorised b128, glc only).
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            for (uint32_t idx = tid; idx < nf4; idx += vjf::kThreads) {
                const float4 xf = ld_f4<true>(xp + tok_off + static_cast<size_t>(idx) * 4u);
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
            const float ss = warp32_sum((q0 + q1) + (q2 + q3));
            if (lane == 0u) s_red[wave] = ss;
            __syncthreads();
            if (tid < vjf::kMix) {
                float tot = s_red[0] + s_red[1];
                tot += s_red[2]; tot += s_red[3]; tot += s_red[4];
                tot += s_red[5]; tot += s_red[6]; tot += s_red[7];
                const float rsqrt = 1.0f / sqrtf(tot / static_cast<float>(hcdim) + a.norm_eps);
                s_mix[tid] *= rsqrt;
            }
            __syncthreads();
            do_sinkhorn = true;
        }
    } else {
        // Decode grid [0 .. 23] = hc_fn rows, [24] = concurrent collapse lane.
        const uint32_t wg = blockIdx.x;
        if (wg < vjf::kMix) {
            const uint32_t row = wg;
            VJGC<float> xp = vjgc<float>(a.x);
#ifdef VJ_DSPARK_V4_LOOKUP
#define VJ_DRAFT_X(off) v4_load_x(off)
#else
#define VJ_DRAFT_X(off) ld_f4<true>(xp + off)
#endif
            VJGC<float> wp = vjgc<float>(a.hc_fn) + static_cast<size_t>(row) * hcdim;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            uint32_t idx = tid;
            // Two-deep b128 loads keep two rows of memory in flight per thread without growing the loop tail.
            for (; idx + vjf::kThreads < nf4; idx += 2u * vjf::kThreads) {
                const size_t off0 = static_cast<size_t>(idx) * 4u;
                const size_t off1 = static_cast<size_t>(idx + vjf::kThreads) * 4u;
                const float4 xf0 = VJ_DRAFT_X(off0);
                const float4 wf0 = ld_f4<false>(wp + off0);
                const float4 xf1 = VJ_DRAFT_X(off1);
                const float4 wf1 = ld_f4<false>(wp + off1);
                a0 = fmaf(xf0.x, wf0.x, a0); a1 = fmaf(xf0.y, wf0.y, a1);
                a2 = fmaf(xf0.z, wf0.z, a2); a3 = fmaf(xf0.w, wf0.w, a3);
                q0 = fmaf(xf0.x, xf0.x, q0); q1 = fmaf(xf0.y, xf0.y, q1);
                q2 = fmaf(xf0.z, xf0.z, q2); q3 = fmaf(xf0.w, xf0.w, q3);
                a0 = fmaf(xf1.x, wf1.x, a0); a1 = fmaf(xf1.y, wf1.y, a1);
                a2 = fmaf(xf1.z, wf1.z, a2); a3 = fmaf(xf1.w, wf1.w, a3);
                q0 = fmaf(xf1.x, xf1.x, q0); q1 = fmaf(xf1.y, xf1.y, q1);
                q2 = fmaf(xf1.z, xf1.z, q2); q3 = fmaf(xf1.w, xf1.w, q3);
            }
            for (; idx < nf4; idx += vjf::kThreads) {
                const size_t off = static_cast<size_t>(idx) * 4u;
                const float4 xf = VJ_DRAFT_X(off);
#undef VJ_DRAFT_X
                const float4 wf = ld_f4<false>(wp + off);
                a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
                a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
            const float dot = warp32_sum((a0 + a1) + (a2 + a3));
            const float x2 = warp32_sum((q0 + q1) + (q2 + q3));
            if (lane == 0u) { s_red[wave] = dot; s_x2red[wave] = x2; }
            __syncthreads();
            if (tid == 0u) {
                float dt = s_red[0] + s_red[1];
                dt += s_red[2]; dt += s_red[3]; dt += s_red[4];
                dt += s_red[5]; dt += s_red[6]; dt += s_red[7];
                float qt = s_x2red[0] + s_x2red[1];
                qt += s_x2red[2]; qt += s_x2red[3]; qt += s_x2red[4];
                qt += s_x2red[5]; qt += s_x2red[6]; qt += s_x2red[7];
                // Every row WG reduces the same x^2 stream in the same order, so the winner's qt is HcNorm for all.
                if (row < 4u) vjg<float>(a.pre)[row] = dt;
                else if (row < 8u) vjg<float>(a.post)[row - 4u] = dt;
                else vjg<float>(a.comb)[row - 8u] = dt;
                s_inv[0] = 1.0f / sqrtf(qt / static_cast<float>(hcdim) + a.norm_eps);
                __threadfence();
                const uint32_t old = atomicAdd(vjg<uint32_t>(a.status), 1u);
                s_won = (old == vjf::kMix - 1u) ? 1u : 0u;
            }
            __syncthreads();
            if (!s_won) return;
            __threadfence();
            if (tid < vjf::kMix) {
                float raw;
                if (tid < 4u) raw = vjf::ld_f32<true>(vjgc<float>(a.pre) + tid);
                else if (tid < 8u) raw = vjf::ld_f32<true>(vjgc<float>(a.post) + (tid - 4u));
                else raw = vjf::ld_f32<true>(vjgc<float>(a.comb) + (tid - 8u));
                s_mix[tid] = raw * s_inv[0];
            }
            __syncthreads();
            do_sinkhorn = true;
            multi_winner = true;
        } else if (wg == vjf::kMix) {
            tfin = 0u;
        } else {
            return;
        }
    }

    if (do_sinkhorn) {
        // hc_split_sinkhorn: lanes 0..31 (16 comb elements in parallel).
        if (wave == 0u) {
            const float* scale = vjgc<float>(a.hc_scale);
            const float* base = vjgc<float>(a.hc_base);
            const uint32_t idx = lane & 15u, row = idx >> 2, col = idx & 3u;
            if (lane < 8u) {
                if (lane < 4u) s_pre[lane] = vj_ds41::sigmoidf(s_mix[lane] * scale[0] + base[lane]) + a.hc_eps;
                else {
                    const uint32_t j = lane - 4u;
                    s_post[j] = 2.0f * vj_ds41::sigmoidf(s_mix[j + 4u] * scale[1] + base[j + 4u]);
                }
            }
            float c = s_mix[8u + idx] * scale[2] + base[8u + idx];
            float m = __shfl(c, static_cast<int>(row * 4u), 32);
            for (uint32_t k = 1u; k < 4u; ++k) {
                const float v = __shfl(c, static_cast<int>(row * 4u + k), 32);
                m = v > m ? v : m;
            }
            const float e = expf(c - m);
            float ssum = __shfl(e, static_cast<int>(row * 4u), 32);
            ssum += __shfl(e, static_cast<int>(row * 4u + 1u), 32);
            ssum += __shfl(e, static_cast<int>(row * 4u + 2u), 32);
            ssum += __shfl(e, static_cast<int>(row * 4u + 3u), 32);
            c = e / ssum + a.hc_eps;
            for (uint32_t it = 0u; it < a.iters; ++it) {
                if (it) {
                    float sr = __shfl(c, static_cast<int>(row * 4u), 32);
                    sr += __shfl(c, static_cast<int>(row * 4u + 1u), 32);
                    sr += __shfl(c, static_cast<int>(row * 4u + 2u), 32);
                    sr += __shfl(c, static_cast<int>(row * 4u + 3u), 32);
                    c = c / (sr + a.hc_eps);
                }
                float sc = __shfl(c, static_cast<int>(col), 32);
                sc += __shfl(c, static_cast<int>(4u + col), 32);
                sc += __shfl(c, static_cast<int>(8u + col), 32);
                sc += __shfl(c, static_cast<int>(12u + col), 32);
                c = c / (sc + a.hc_eps);
            }
            if (lane < 16u) s_comb[idx] = c;
        }
        __syncthreads();
        if (tid < vjf::kHc) {
            vjg<float>(a.pre)[static_cast<size_t>(tfin) * 4u + tid] = s_pre[tid];
            vjg<float>(a.post)[static_cast<size_t>(tfin) * 4u + tid] = s_post[tid];
        }
        if (tid < 16u) vjg<float>(a.comb)[static_cast<size_t>(tfin) * 16u + tid] = s_comb[tid];
        if (multi_winner) {
            __syncthreads();
            if (tid == 0u) {
                __threadfence();
                atomicExch(vjg<uint32_t>(a.status), 0u);
            }
            return;
        }
    }

    // ---- hc_pre: y[d] = sum_k pre_in[k] * x[k][d], vectorised b128, accumulate sum(y^2) on the fly --------
    const uint32_t dim4 = dim >> 2;
    const size_t xbase = static_cast<size_t>(tfin) * hcdim;
    VJGC<float> xp = vjgc<float>(a.x);
    const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in) + static_cast<size_t>(tfin) * 4u);
#ifndef VJ_HC_VERIFY_ROWS
    float4* sy4 = reinterpret_cast<float4*>(s_y);
#endif
    const size_t dstr = dim;
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    for (uint32_t idx = tid; idx < dim4; idx += vjf::kThreads) {
        const size_t off = xbase + static_cast<size_t>(idx) * 4u;
#ifdef VJ_DSPARK_V4_LOOKUP
        const float4 x0 = v4_load_x(off), x1 = x0, x2 = x0, x3 = x0;
        for (unsigned j = 0; j < 4; ++j) vjg<float4>(a.x)[idx+j*dim4] = x0;
#else
        const float4 x0 = ld_f4<true>(xp + off);
        const float4 x1 = ld_f4<true>(xp + off + dstr);
        const float4 x2 = ld_f4<true>(xp + off + 2u * dstr);
        const float4 x3 = ld_f4<true>(xp + off + 3u * dstr);
#endif
        float4 y;
#ifdef VJ_HC_VERIFY_ROWS
        y.x = vjf::hc_verify_collapse(pin.x, pin.y, pin.z, pin.w, x0.x, x1.x, x2.x, x3.x);
        y.y = vjf::hc_verify_collapse(pin.x, pin.y, pin.z, pin.w, x0.y, x1.y, x2.y, x3.y);
        y.z = vjf::hc_verify_collapse(pin.x, pin.y, pin.z, pin.w, x0.z, x1.z, x2.z, x3.z);
        y.w = vjf::hc_verify_collapse(pin.x, pin.y, pin.z, pin.w, x0.w, x1.w, x2.w, x3.w);
#else
        y.x = (pin.x * x0.x + pin.y * x1.x) + (pin.z * x2.x + pin.w * x3.x);
        y.y = (pin.x * x0.y + pin.y * x1.y) + (pin.z * x2.y + pin.w * x3.y);
        y.z = (pin.x * x0.z + pin.y * x1.z) + (pin.z * x2.z + pin.w * x3.z);
        y.w = (pin.x * x0.w + pin.y * x1.w) + (pin.z * x2.w + pin.w * x3.w);
        sy4[idx] = y;
#endif
        y0 = fmaf(y.x, y.x, y0); y1 = fmaf(y.y, y.y, y1);
        y2 = fmaf(y.z, y.z, y2); y3 = fmaf(y.w, y.w, y3);
    }
    float ssy = warp32_sum((y0 + y1) + (y2 + y3));
    if (lane == 0u) s_red[wave] = ssy;
    __syncthreads();
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1];
        tot += s_red[2]; tot += s_red[3]; tot += s_red[4];
        tot += s_red[5]; tot += s_red[6]; tot += s_red[7];
        s_inv[0] = 1.0f / sqrtf(tot / static_cast<float>(dim) + a.norm_eps);
    }
    __syncthreads();
    const float rsqrt2 = s_inv[0];
    const bool has_gamma = (a.norm_w != 0ull);
#ifndef VJ_HC_VERIFY_ROWS
    if (has_gamma) {
        const VJGC<float> nw = vjgc<float>(a.norm_w);
        for (uint32_t idx = tid; idx < dim4; idx += vjf::kThreads) {
            float4 yv = sy4[idx];
            const float4 gv = ld_f4<false>(nw + static_cast<size_t>(idx) * 4u);
            yv.x = (yv.x * rsqrt2) * gv.x;
            yv.y = (yv.y * rsqrt2) * gv.y;
            yv.z = (yv.z * rsqrt2) * gv.z;
            yv.w = (yv.w * rsqrt2) * gv.w;
            sy4[idx] = yv;
        }
        __syncthreads();
    }

#endif
    // ---- gamma, then the Q8_1 / int8+scale / bf16 / fp32 images -----------------------------------------------
    // When norm_w == 0 the RMSNorm collapse matches the unabsorbed kernel: quantise raw y and fold rsqrt2 into the
    // block scale, so an absorbed gamma (weights pre-scaled, norm_w=0) produces the same Q8 codes as RmsF32.
    const uint32_t nb = dim >> 5;
    const uint32_t qflags = a.flags & (kOutF32 | kOutBf16 | kOutQ8 | kOutQ8_1);
    if (qflags) {
        VJG<int8_t> yq = vjg<int8_t>(a.yq8);
        VJG<uint16_t> yb = vjg<uint16_t>(a.ybf16);
        VJG<float> yf = vjg<float>(a.y);
        VJG<float> ys = vjg<float>(a.yq8s);
        VJG<VjQ8_1Block> y1 = vjg<VjQ8_1Block>(a.yq1);
        for (uint32_t b = wave; b < nb; b += 8u) {
            const uint32_t c = b * 32u + lane;
#ifdef VJ_HC_VERIFY_ROWS
            // Re-read the immutable residual in 32-column blocks. No full-row LDS image.
#ifdef VJ_DSPARK_V4_LOOKUP
            const float vx = id < e.aux0 ? embed[c] : 0.f;
            const float y = vjf::hc_verify_collapse(pin.x,pin.y,pin.z,pin.w,vx,vx,vx,vx);
#else
            const auto p = xp + xbase + c;
            const float y = vjf::hc_verify_collapse(pin.x, pin.y, pin.z, pin.w,
                                                      p[0], p[dim], p[2u * dim], p[3u * dim]);
#endif
            const float raw = has_gamma ? (y * rsqrt2) * vjgc<float>(a.norm_w)[c] : y;
#else
            const float raw = s_y[c];
#endif
            const float v = has_gamma ? raw : raw * rsqrt2;
            if (a.y) yf[static_cast<size_t>(tfin) * dim + c] = v;
            if (a.ybf16) yb[static_cast<size_t>(tfin) * dim + c] = vjf::f2bf(v);
            if (a.yq8 || a.yq8s || a.yq1) {
                const float amax = warp32_max(fabsf(raw));
                const float d0 = vjf::q8_scale(amax);
                const float d = has_gamma ? d0 : d0 * rsqrt2;
                const int8_t code = vjf::q8_code(raw, amax);
                if (a.yq8) yq[static_cast<size_t>(tfin) * dim + c] = code;
                if (a.yq8s) ys[static_cast<size_t>(tfin) * nb + b] = d;
                if (a.yq1) {
                    VjQ8_1Block* blk = y1 + static_cast<size_t>(tfin) * nb + b;
                    blk->qs[lane] = code;
                    int32_t sum = static_cast<int32_t>(code);
                    for (uint32_t s = 16u; s >= 1u; s >>= 1u)
                        sum += __shfl_xor(sum, static_cast<int>(s), 32);
                    if (lane == 0u) {
                        blk->d = vjf::f2h(d);
                        blk->s = vjf::f2h(d * static_cast<float>(sum));
                    }
                }
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
    }
}
