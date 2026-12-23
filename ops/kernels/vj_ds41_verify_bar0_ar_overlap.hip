// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_BAR0_AR_OVERLAP=1 (opt-in, default OFF): split-publish BAR0 AllReduce overlap kernels.
//   vj_ds41_fitq_w4_combine_ar     : FitQ batch shared-W4-down + 6-plane combine + FP16 push + epoch publish
//   vj_ds41_verify_trunk_mega_post_push : RC1 wo_b dense + FP16 push + epoch publish (no poll/consume)
//   vj_ds41_verify_ar_consume      : poll + acquire + unchanged v5 reduce/out/HC (Mega and MoE forms)
// The arithmetic, wire bytes, FP16 rounding, reduce order and HC epilogue are identical to the stock
// kernels (vj_ds41_fitq_w4_combine, vj_ds41_verify_trunk_mega_post, vj_ds41_verify_ar_post_v5);
// only the epoch flag publish and the peer-flag poll are split into separate packets so the PCIe
// flight + peer skew overlap the producer tail, the consume packet launch and the ACF fences.
#include "vj_ds41_verify_trunk_mega.hpp"
#include "vj_ds41_verify_wob_ar_v6.hpp"
#include "vj_ds41_bar0_ar_overlap_abi.hpp"
#include "vj_ds41_bar0_ar_overlap.hpp"

#if defined(__HIP_DEVICE_COMPILE__)
namespace {
using Vec4 = unsigned __attribute__((ext_vector_type(4)));
}
#endif

// ---------------------------------------------------------------------------------------------
// FitQ batch push-fused combine (replaces vj_ds41_fitq_w4_combine + the v5 push of its AR packet).
// Geometry: 40 work-groups x 1024 threads, one work-group per 128-column v5 AR tile.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024, 1)
    __attribute__((amdgpu_num_vgpr(48))) void vj_ds41_fitq_w4_combine_ar(const vjbar0ov::CombineArArgs a) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr unsigned kBufStride = 132u;  // 128 logical columns + 4 pad for the col+(col>>5) swizzle
    __shared__ float tile_buf[12 * kBufStride];
    __shared__ float weights[72];
    const unsigned t = threadIdx.x, tile = blockIdx.x, M = a.M;
    if (tile >= vjbar0ov::kTiles || M < 1u || M > 12u || blockDim.x != vjbar0ov::kCombineThreads) return;
    __builtin_assume(M >= 1u && M <= 12u);
    const unsigned lane = t & 7u, r16 = t >> 3u;
    const unsigned row = tile * 128u + r16;  // 0..5119, identical row -> byte offset map
    unsigned off;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off) : "v"(row), "s"(432u));
    if (t < 6u * M) {
        int id = vjbar0ov::fitq_gptr<const int>(a.idx)[t];
        float r = vjbar0ov::fitq_gptr<const float>(a.w)[t];
        bool live = vjbar0ov::fitq_slot_active(id, r);
        if (live && unsigned(id) >= a.experts) vjbar0ov::fitq_mark_status(a.status);
        weights[t] = live && unsigned(id) < a.experts ? r : 0.f;
    }
    // Phase 1: shared-expert W4 down (slot 6) for this tile, identical per-(m,row) arithmetic and
    // 8-lane sum8 order as the 16-row stock kernel.
    auto rs = vjbar0ov::fitq_srd(a.sh_down_img), q = vjbar0ov::fitq_srd(a.eaq);
#pragma nounroll
    for (unsigned m = 0; m < M; ++m) {
        float acc = 0.f;
#pragma unroll
        for (unsigned k = 0; k < 24; k += 8) {
            unsigned i = k + lane;
            asm volatile("" : "+v"(i) : "v"(acc));
            unsigned b = (7u * m + 6u) * 24u + i;
            uint4 w = vjbar0ov::fitq_ld_b128<3>(rs, off + 16u * i), x = vjbar0ov::fitq_ld_b128<0>(q, 32u * b),
                  y = vjbar0ov::fitq_ld_b128<0>(q, 32u * b + 16u);
            unsigned sc = vjbar0ov::fitq_ld_b16<3>(rs, off + 384u + 2u * i);
            float s = vjbar0ov::fitq_gptr<const float>(a.eas)[b];
            int sum = vjbar0ov::fitq_gptr<const int>(a.easum)[b];
            asm volatile(""
                         : "+v"(sc), "+v"(s), "+v"(sum)
                         : "v"(__builtin_bit_cast(Vec4, x)), "v"(__builtin_bit_cast(Vec4, y)),
                           "v"(__builtin_bit_cast(Vec4, w)));
            __builtin_amdgcn_sched_barrier(0);
            acc = fmaf(vjbar0ov::fitq_h2f(sc) * s,
                       float(vjbar0ov::fitq_dot_q4_bias(w, x, y) - 8 * sum), acc);
        }
        float y = vjbar0ov::fitq_sum8(acc);
        if (!lane) tile_buf[m * kBufStride + r16 + (r16 >> 5)] = y;
    }
    __syncthreads();
    // Phase 2: combine the six routed planes (down_img) with this tile's shared value. One (m, c4)
    // task = four consecutive columns, exactly the stock float4/combine7 arithmetic.
    const unsigned ntasks = M * 32u;
    bool invalid_wire = false;
    for (unsigned task = t; task < ntasks; task += vjbar0ov::kCombineThreads) {
        const unsigned m = task >> 5u, c4 = task & 31u, col0 = c4 * 4u;
        float4 v[6];
#pragma unroll
        for (unsigned j = 0; j < 6; ++j)
            v[j] = vjbar0ov::fitq_gptr<const float4>(a.down_img)[(m * 6u + j) * 1280u + tile * 32u + c4];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            float p[6];
#pragma unroll
            for (unsigned j = 0; j < 6; ++j) {
                float rw = weights[m * 6u + j];
                float y = c == 0 ? v[j].x : c == 1 ? v[j].y : c == 2 ? v[j].z : v[j].w;
                p[j] = rw ? y * rw : 0.f;
                asm("" : "+v"(p[j]));
            }
            const unsigned swc = col0 + c + ((col0 + c) >> 5);
            const float sum = vjbar0ov::fitq_combine7(p[0], p[1], p[2], p[3], p[4], p[5],
                                                      tile_buf[m * kBufStride + swc]);
            invalid_wire |= !vegajet::vmar::ar_finite_half(sum);
            const unsigned oc = tile * 128u + col0 + c;
            vjbar0ov::fitq_gptr<float>(a.out)[m * 5120u + oc] = sum;  // FP32 partial mirror (old a.ar.out)
            tile_buf[m * kBufStride + swc] = sum;                     // push image (same value)
        }
    }
    if (invalid_wire && a.status) atomicOr(vjg<uint32_t>(a.status), 2u);
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    // Phase 3: FP16 wire push of this tile + per-tile epoch publish (no poll, no consume).
    if (t < M * vjds41split::v5::pushes) vjbar0ov::push_rows<vjbar0ov::CombineArArgs, kBufStride, true>(a, tile, t, tile_buf);
    vjbar0ov::publish_only(a, tile, t);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}

// ---------------------------------------------------------------------------------------------
// RC1 attention AR push half (replaces vj_ds41_verify_trunk_mega_post):
// identical dense wo_b (vjtm::project / strip / reduce / store), FP32 partial mirror, FP16 push and
// epoch publish; the poll + reduce + HC move to vj_ds41_verify_ar_consume.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024, 1)
    __attribute__((amdgpu_num_vgpr(48))) void vj_ds41_verify_trunk_mega_post_push(const vjwar6::Args f) {
#if defined(__HIP_DEVICE_COMPILE__)
    using namespace vjwar6;
    const auto& a = f.ar;
    const auto& d = f.d;
    const uint32_t max_m = a.M == 1u ? 1u : (a.M <= narrow::kMaxM ? narrow::kMaxM : kMaxM);
    if (!supported(f, max_m) || (d.cols != 2048 && d.cols != 3072 && d.cols != 4096) ||
        gridDim.x != kTiles || blockDim.x != kThreads) return;
    const unsigned t = threadIdx.x, tile = blockIdx.x, row = tile * kRows + t / 8;
    constexpr unsigned F = vjdensev3::kW4A4;
    union Tile {
        vjdensev3::Stage<6, F> narrow;
        vjdensev3::Stage<12, F> wide;
        float partial[kMaxM * kRows];
    };
    __shared__ Tile storage;
    auto store = [&](unsigned m, float acc) {
        float y = vjtm::reduce(acc);
        if (!(t % 8)) {
            vjdensev3::tb_store_f32(d.y_a, row + m * b::kDim, y);
            storage.partial[m * kRows + t / 8] = y;
        }
    };
    if (a.M == 1) {
        float y = d.cols == 2048 ? vjtm::strip<false, 8>(d, false, row, 0, 0, 0.f, t % 8)
                                 : vjtm::strip<false, 12>(d, false, row, 0, 0, 0.f, t % 8);
        if (d.cols == 4096) y = vjtm::strip<false, 4>(d, false, row, 0, 96, y, t % 8);
        store(0, y);
    } else if (a.M == 2) {
        float y = 0.f;
        float x = vjtm::strip<false, 8, true>(d, false, row, 0, 0, 0.f, t % 8, &y);
        if (d.cols >= 3072) x = vjtm::strip<false, 4, true>(d, false, row, 0, 64, x, t % 8, &y);
        if (d.cols == 4096) x = vjtm::strip<false, 4, true>(d, false, row, 0, 96, x, t % 8, &y);
        store(0, x);
        store(1, y);
    } else if (a.M <= 6) vjtm::project<6, F>(d, storage.narrow, false, row, store);
    else vjtm::project<12, F>(d, storage.wide, false, row, store);
    __syncthreads();
    if (t < a.M * vjds41split::v5::pushes) vjbar0ov::push_rows(a, tile, t, storage.partial);
    vjbar0ov::publish_only(a, tile, t);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}

// ---------------------------------------------------------------------------------------------
// Poll + acquire + unchanged v5 reduce/out/HC consume. ABI = vjds41split::ArArgs (128 B, epoch at
// 120) so the template cache's Bar0 epoch patch keeps working untouched. Handles both AR forms:
//   write_out=1 (FitQ batch MoE): reduces to `out` (FP32) and applies post_update_moe when hc != 0;
//   write_out=0 (Mega attention): writes the tile verdict and applies post_update when hc != 0.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6)
    void vj_ds41_verify_ar_consume(const vjds41split::ArArgs a) {
#if defined(__HIP_DEVICE_COMPILE__)
    using namespace vjds41split;
    const uint32_t tid = threadIdx.x, tile = blockIdx.x, M = a.M;
    if (tile >= vjds41batch::kTiles || M < vjds41batch::kMinM || M > kArV5MaxM) return;
    __shared__ uint32_t s_ok, abort_down;
    __shared__ v5::Weights mix[4 * kArV5MaxM];
    if (!tid) {
        s_ok = 1u;
        if (a.write_out) abort_down = v5::reject_partial(a) ? 1u : 0u;
    }
    // Stage the transposed HC mix (as the stock kernels do) before the wait's workgroup barrier.
    const uint32_t mk = tid - (kArV5Threads - 64u);
    if (a.hc && mk < 4u * M) mix[mk] = v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);
    __syncthreads();
    if (a.write_out && abort_down) return;
    const bool ok = vjbar0ov::wait_and_acquire(a, tile, tid, &s_ok);
    if (a.write_out) v5::finish_opt_t<true, kArV5Threads>(a, tile, tid, ok, mix);
    else v5::finish_opt_t<false, kArV5Threads>(a, tile, tid, ok, mix);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}
