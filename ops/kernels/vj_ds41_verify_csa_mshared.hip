// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_CSA_M_SHARED=1: clean-slate M-token shared-KV verify CSA attention.
//
// One 512-thread workgroup owns one (local head) and ALL M rows (M<=4 object or
// M=5..6 object). Every physical window/compressed KV row is decoded once and
// updates all tokens it is visible to, eliminating the M-fold decode stream and
// the Split-KV partial + reduce launch for ctx<=512. Q lives in LDS
// (M*512*4 B), each lane owns one dim (M accumulator regs), and the compact
// selection multiplicity table counts duplicate selections without expanding
// the union. No cross-WG spin waits or workspace traffic.
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_csa_mshared.hpp"

#ifndef VJ_CSA_MSHARED_MAXM
#define VJ_CSA_MSHARED_MAXM 6
#endif
#if VJ_CSA_MSHARED_MAXM != 4 && VJ_CSA_MSHARED_MAXM != 6
#error "VJ_CSA_MSHARED_MAXM must be 4 or 6"
#endif

namespace {
namespace ms = vjmshared;
constexpr uint32_t kMaxM = VJ_CSA_MSHARED_MAXM;
constexpr uint32_t kThreads = 512u, kWaves = 8u, kBatch = 2u;

__device__ __forceinline__ float exp_le0(float x) {
    return (x < -87.0f) ? 0.0f : __expf(x);
}

__device__ __forceinline__ float wave_sum64(float v) {
#ifdef __HIPCC__
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x401F));
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x201F));
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x101F));
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x081F));
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x041F));
    return v + __shfl_xor(v, 32, 64);
#else
    return v;
#endif
}

// One dim per lane (d = tid in [0,512)).
__device__ __forceinline__ void decode_row_dim(ms::csa_gcu8_t* row, bool iswin, uint32_t tid,
                                               float* k) {
    if (iswin) {
        const float bs = ms::e8m0_scaled(row[512u + (tid >> 5u)]);
        *k = ms::e4_scaled8(row[tid]) * bs;
    } else {
        const uint32_t byte = row[tid >> 1u];
        const uint32_t nib = (tid & 1u) ? (byte >> 4u) : (byte & 15u);
        const float bs = ms::e4_scaled8(row[256u + (tid >> 4u)]) * 256.0f;
        *k = ms::e2m1(nib) * bs;
    }
}

__device__ __forceinline__ void body(vjds41verifyattn::CsaMSharedMArgs args) {
    using namespace vjds41spec;
    using namespace vjds41verifyattn;
    const uint32_t tid = threadIdx.x, local = blockIdx.x;
    const auto c = args.attn.csa;
    const uint32_t h0 = ms::head0(c), lh = ms::local_heads(c);
    const uint32_t M = args.M, head = h0 + local;
    const uint32_t nl = (c.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const uint32_t nr = (c.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    const bool bad = !ms::validate(c) || M < 2u || M > kMaxM || !lh || h0 + lh > c.heads ||
                     nl > h0 || nr > c.heads - h0 - lh || nl + nr > lh ||
                     gridDim.x != lh || gridDim.y != 1u || gridDim.z != 1u || blockDim.x != kThreads;
    if (bad) {
        if (c.status && blockIdx.x == 0u && tid == 0u)
            *reinterpret_cast<csa_gu32*>(uintptr_t(c.status)) = 1u;
        return;
    }

    __shared__ float q_lds[kMaxM * 512u];
    __shared__ uint8_t counts[kMaxM * 512u];
    __shared__ float partial[kBatch][kWaves][kMaxM];
    __shared__ float params[kBatch][2][kMaxM];
    __shared__ float state[kMaxM][2];
    __shared__ uint8_t row_mult[kBatch][kMaxM];
    __shared__ uint32_t nuniq_s, nwin_s;

    // Load all M query heads into LDS once; zero the multiplicity table.
    #pragma nounroll
    for (uint32_t m = 0; m < M; ++m) {
        const auto qp = vjgc<float>(c.qh + uint64_t(m) * args.attn.q_stride + uint64_t(local) * 512u * 4u);
        q_lds[m * 512u + tid] = qp[tid];
        counts[m * 512u + tid] = 0u;
    }
    if (tid < M) {
        state[tid][0] = -1e30f;
        state[tid][1] = 0.0f;
    }
    const uint32_t pos0 = c.pos;
    const int64_t p_start = pos0 >= 127u ? int64_t(pos0) - 127 : 0;
    const int64_t p_end = int64_t(pos0) + M - 1;
    if (tid == 0u) nwin_s = static_cast<uint32_t>(p_end - p_start + 1);
    __syncthreads();

    // Build per-token selection multiplicity counts[m][idx] (clamped at 255).
    if (tid < M) {
        const uint32_t pos = pos0 + tid;
        const uint32_t cv = c.pad > 0u ? (pos + 1u) / c.pad : c.cmp_visible;
        const uint32_t n = c.n_sel < cv ? c.n_sel : cv;
        const auto sel = vjgc<int32_t>(c.sel + uint64_t(tid) * args.attn.sel_stride);
        // W72 VJ_DS41_SKIP_IDX_SHORT: identity selection while cv <= n_sel; never read a stale sel.
        const bool short_idx = cv <= c.n_sel;
        #pragma nounroll
        for (uint32_t j = 0; j < n; ++j) {
            const int32_t idx = short_idx ? int32_t(j) : sel[j];
            if (idx >= 0 && uint32_t(idx) < cv) {
                uint8_t& slot = counts[tid * 512u + uint32_t(idx)];
                if (slot < 255u) slot += 1u;
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t nu = 0;
        #pragma nounroll
        for (uint32_t idx = 0; idx < 512u; ++idx) {
            bool any = false;
            #pragma nounroll
            for (uint32_t m = 0; m < M; ++m)
                if (counts[m * 512u + idx] != 0u) any = true;
            if (any) ++nu;
        }
        nuniq_s = nu;
    }
    __syncthreads();

    float acc[kMaxM];
    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

    const uint32_t nwin = nwin_s, total = nwin + nuniq_s;
    uint32_t cmp_cursor = 0;
    float kv[kBatch];

    #pragma nounroll
    for (uint32_t base = 0; base < total; base += kBatch) {
        // Every lane computes the same masks. Keep them local: a faster wave
        // can start the next batch before other waves finish consuming this one.
        uint32_t row_mask[kBatch];
        // ---- decode up to kBatch physical rows once + wave-reduce dot partials ----
        #pragma unroll
        for (uint32_t r = 0; r < kBatch; ++r) {
            const uint32_t rid = base + r;
            uint32_t mask = 0u;
            kv[r] = 0.0f;
            if (rid < total) {
                int64_t p = 0;
                uint32_t cidx = 0;
                if (rid < nwin) {
                    p = p_start + int64_t(rid);
                    #pragma nounroll
                    for (uint32_t m = 0; m < M; ++m) {
                        const int64_t pos = int64_t(pos0) + int64_t(m);
                        const int64_t lo = pos >= 127 ? pos - 127 : 0;
                        if (p >= lo && p <= pos) mask |= 1u << m;
                    }
                    uint64_t row_va;
                    if (p < int64_t(pos0)) {
                        const uint32_t owner = static_cast<uint32_t>((p - int64_t(pos0)) & 127);
                        if (owner > 0u && owner < M)
                            row_va = args.attn.undo + uint64_t(owner) * kWinBytes;
                        else row_va = c.win + uint64_t(uint32_t(p) & 127u) * c.win_stride;
                    } else {
                        row_va = c.win + uint64_t(uint32_t(p) & 127u) * c.win_stride;
                    }
                    decode_row_dim(ms::row_ptr(row_va), true, tid, &kv[r]);
                } else {
                    while (cmp_cursor < 512u) {
                        const uint32_t idx = cmp_cursor++;
                        bool any = false;
                        #pragma nounroll
                        for (uint32_t m = 0; m < M; ++m)
                            if (counts[m * 512u + idx] != 0u) any = true;
                        if (any) { cidx = idx; break; }
                    }
                    #pragma nounroll
                    for (uint32_t m = 0; m < M; ++m) {
                        const uint8_t cnt = counts[m * 512u + cidx];
                        if (cnt) { mask |= 1u << m; if (tid == 0u) row_mult[r][m] = cnt; }
                    }
                    decode_row_dim(ms::row_ptr(c.cmp + uint64_t(cidx) * c.cmp_stride), false, tid, &kv[r]);
                }
                #pragma nounroll
                for (uint32_t m = 0; m < M; ++m) {
                    if (mask & (1u << m)) {
                        float d = q_lds[m * 512u + tid] * kv[r];
                        d = wave_sum64(d);
                        if ((tid & 63u) == 0u) partial[r][tid >> 6u][m] = d;
                    } else if ((tid & 63u) == 0u) {
                        partial[r][tid >> 6u][m] = 0.0f;
                    }
                }
            } else if ((tid & 63u) == 0u) {
                #pragma nounroll
                for (uint32_t m = 0; m < M; ++m) partial[r][tid >> 6u][m] = 0.0f;
            }
            row_mask[r] = mask;
        }
        __syncthreads();  // barrier A: partials and multiplicities visible

        if (tid < M) {
            #pragma unroll
            for (uint32_t r = 0; r < kBatch; ++r) {
                if ((row_mask[r] & (1u << tid)) == 0u) continue;
                const uint32_t m = tid;
                const auto& pr = partial[r];
                const float s = ((((pr[0][m] + pr[1][m]) + (pr[2][m] + pr[3][m])) +
                                  ((pr[4][m] + pr[5][m]) + (pr[6][m] + pr[7][m]))) *
                                 c.softmax_scale);
                const float cm = (base + r < nwin) ? 1.0f : float(row_mult[r][m]);
                const float oldm = state[m][0], oldl = state[m][1];
                float alpha, w, newm, newl;
                if (s > oldm) {
                    alpha = exp_le0(oldm - s);
                    w = cm;
                    newm = s;
                    newl = fmaf(oldl, alpha, cm);
                    params[r][0][m] = alpha;
                    params[r][1][m] = -w;  // negative sentinel = new-max branch
                } else {
                    alpha = 1.0f;
                    const float ew = exp_le0(s - oldm);
                    w = cm * ew;
                    newm = oldm;
                    newl = oldl + w;
                    params[r][0][m] = alpha;
                    params[r][1][m] = w;
                }
                state[m][0] = newm;
                state[m][1] = newl;
            }
        }
        __syncthreads();  // barrier B: update parameters visible to every lane

        #pragma unroll
        for (uint32_t r = 0; r < kBatch; ++r) {
            const uint32_t rm = row_mask[r];
            if (!rm) continue;
            #pragma unroll
            for (uint32_t m = 0; m < kMaxM; ++m) {
                if (m < M && (rm & (1u << m))) {
                    const float alpha = params[r][0][m];
                    const float sw = params[r][1][m];
                    if (sw < 0.0f) {
                        const float w = -sw;
                        if (base + r < nwin) acc[m] = fmaf(acc[m], alpha, kv[r]);
                        else acc[m] = fmaf(acc[m], alpha, w * kv[r]);
                    } else {
                        acc[m] = fmaf(sw, kv[r], acc[m]);
                    }
                }
            }
        }
    }
    __syncthreads();

    const float sinkv = vjgc<float>(c.sink)[head];
    const auto rope = vjgc<float>(c.rope);
    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) {
        if (m >= M) continue;
        const uint32_t pos = pos0 + m;
        const float mx = state[m][0], lsum = state[m][1];
        const float den = lsum + exp_le0(sinkv - mx);
        const float bv = vj_csa::bf16_round(acc[m] / den);
        const float nb = __shfl_xor(bv, 1, 64);
        if ((tid & 1u) != 0u) continue;
        const uint32_t pair = tid >> 1u;
        float x = bv, y = nb;
        if (pair >= 224u) {
            const float angle = float(pos) * rope[pair - 224u];
            float sn, cs, rx, ry;
            vj_csa::sincosf_local(angle, &sn, &cs);
            vj_csa::rope_pair(x, y, cs, sn, -1, &rx, &ry);
            x = rx; y = ry;
        }
        auto* out = reinterpret_cast<csa_gu32*>(uintptr_t(c.oq + uint64_t(m) * args.attn.out_stride));
        out[head * 256u + pair] = uint32_t(vj_csa::f32_to_bf16(x)) |
                                   (uint32_t(vj_csa::f32_to_bf16(y)) << 16u);
        if (!(args.attn.ultra_short && pos < 128u)) {
            for (uint32_t h = local; h < c.heads; h += lh)
                if (h < h0 || h >= h0 + lh) out[h * 256u + pair] = 0u;
        } else if (local < nl + nr) {
            const uint32_t h = (local < nl ? h0 - nl : h0 + lh - nl) + local;
            out[h * 256u + pair] = 0u;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
} // namespace

#if VJ_CSA_MSHARED_MAXM == 4
extern "C" __global__ __launch_bounds__(512, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_csa_mshared_m4(vjds41verifyattn::CsaMSharedMArgs args) { body(args); asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory"); }
#else
extern "C" __global__ __launch_bounds__(512, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_csa_mshared_m6(vjds41verifyattn::CsaMSharedMArgs args) { body(args); asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory"); }
#endif
