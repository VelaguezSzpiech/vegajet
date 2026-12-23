// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_MULTISLOT_BATCH_OPT=1: slot-aware batched decode attention and
// rope/ring kernels.  One launch processes one independent root row per
// concurrent sequence slot (gridDim.z = M rows for attention, gridDim.y = M
// for rope) instead of M serial token-inner launches per layer.
//
// All arithmetic bodies are the existing verified linear verify bodies:
//   verify_csa_body / verify_csa_reduce_body (vj_ds41_verify_csa_attn_m.hiph)
//   attn_chain_side_pair + ring quantization path (vj_ds41_csa.hip)
// Rows are independent slots, so no row can overwrite another row's live
// window: passing M_undo = m_row + 1 makes verify_csa_window_va's owner test
// (owner > m_row && owner < M_undo) identically false and never touches undo.
#ifndef VJ_DS41_CSA_PART
#define VJ_DS41_CSA_PART 8
#endif
#ifndef VJ_DS41_CSA_SLOT_BUILD
#define VJ_DS41_CSA_SLOT_BUILD 1
#endif
#ifndef VJ_DS41_SLOT_BASE_INCLUDED
#define VJ_DS41_SLOT_BASE_INCLUDED 1
#include "ops/kernels/vj_ds41_csa.hip"
#endif
#include "ops/kernels/vj_ds41_slot_batch.hpp"
#ifndef VJ_DS41_SLOT_ATTN_PART
#define VJ_DS41_SLOT_ATTN_PART 0
#endif

namespace vjslot_dev {
using namespace vjds41verifyattn;

VJ_CSA_HD vjds41spec::MlaLatentArgs slot_csa_row(const vjslot::SlotCsaArgs& a, uint32_t m) {
    vjds41spec::MlaLatentArgs row = a.attn.csa;
    row.pos = a.pos[m];
    row.win = a.attn.csa.win + uint64_t(a.slot[m]) * a.win_stride;
    row.cmp = a.attn.csa.cmp + uint64_t(a.slot[m]) * a.cmp_stride;
    row.qh = a.attn.csa.qh + uint64_t(m) * a.attn.q_stride;
    row.oq = a.attn.csa.oq + uint64_t(m) * a.attn.out_stride;
    row.sel = a.attn.csa.sel + uint64_t(m) * a.attn.sel_stride;
    // Baseline csa_attn uses one kSplitWsBytes workspace per invocation
    // (head-addressed slots plus 64 barrier lines).  Each independent row owns
    // a disjoint slice so concurrent Split-KV rows never share a barrier line.
    if (a.attn.csa.os) row.os = a.attn.csa.os + uint64_t(m) * vjmla_abi::kSplitWsBytes;
    return row;
}
}  // namespace vjslot_dev

#if !defined(VJ_DS41_CSA_CPU_EMU)
#if VJ_DS41_SLOT_ATTN_PART == 0
extern "C" __global__ __launch_bounds__(256, 6)
__attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_slot_csa_attn_m(vjslot::SlotCsaArgs a) {
    const uint32_t m = blockIdx.z;
    if (m >= vjslot::kMaxRows || a.attn.ultra_short > 1u) return;
    const auto row = vjslot_dev::slot_csa_row(a, m);
    csa_attn_body(row);
    vjmla::drain_all();
    __builtin_amdgcn_s_waitcnt(0);
}
#endif  // VJ_DS41_SLOT_ATTN_PART == 0

#if VJ_DS41_SLOT_ATTN_PART == 1
// Slot-aware rope-tail + fp32->bf16->ring write.  Byte-identical per row to
// vj_ds41_rope_ring_fused: the side tasks rotate the packed row arena and the
// ring task writes the slot's window ring at pos[m] % ring_slots.
extern "C" __global__ __launch_bounds__(256)
void vj_ds41_slot_rope_m(vjslot::SlotRopeArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= a.M || m >= vjslot::kMaxRows) { __builtin_amdgcn_s_waitcnt(0); return; }
    const uint32_t n = a.n < vjds41spec::kRopeMultiMax ? a.n : vjds41spec::kRopeMultiMax;
    const uint32_t ring_task = a.ring_task < n ? a.ring_task : 0u;
    const uint32_t nvec = 1u * (a.D >> 2);
    const uint32_t ring_wgs = (nvec + blockDim.x - 1u) / blockDim.x;
    const uint32_t rope_wgs = gridDim.x > ring_wgs ? gridDim.x - ring_wgs : 0u;
    const uint32_t pos_row = a.pos[m];
    if (blockIdx.x >= rope_wgs) {
        const uint32_t j = (blockIdx.x - rope_wgs) * blockDim.x + threadIdx.x;
        if (j >= nvec) { __builtin_amdgcn_s_waitcnt(0); return; }
        const uint32_t nb = a.D >> 5;
        const uint32_t gb = j >> 3;
        const uint32_t sub = j & 7u;
        const uint32_t t = gb / nb;
        const uint32_t b = gb - t * nb;
        const uint32_t pos = pos_row + t;
        const uint32_t slot_id = (a.slot_packed >> (4u * m)) & 15u;
        const uint64_t ring_dst = a.ring_dst_base + uint64_t(slot_id) * a.ring_dst_stride;
        const uint64_t xbase = a.x[ring_task] + uint64_t(m) * a.x_stride[ring_task];
        csa_gcf32* src = (csa_gcf32*)(uintptr_t)xbase;
        csa_gf32* srcw = (csa_gf32*)(uintptr_t)xbase;
        const uint32_t d0 = b * 32u + sub * 4u;
        const size_t base = (size_t)t * a.D + d0;
        // Four scalar tail-pair loads/stores: this kernel's work is dominated
        // by the ring write, and the audit rule requires vector loads to
        // amortize their waits (x4_per_wait >= 2.5). Keep the natural scalar
        // pair layout instead of a single isolated dwordx4.
        volatile csa_gcf32* vsrc = src;
        float x0 = vsrc[base], x1 = vsrc[base + 1u], x2 = vsrc[base + 2u], x3 = vsrc[base + 3u];
        if (b >= nb - 2u) {
            const uint32_t tail0 = a.D - 64u;
            const uint32_t pair0 = (d0 - tail0) >> 1;
            csa_gcf32* tab = (csa_gcf32*)(uintptr_t)a.table[ring_task];
            const float rpos = (float)(pos_row + uint32_t(a.pos_delta[ring_task]));
            const int32_t sign = a.sign[ring_task];
            float s, c;
            vj_csa::sincosf_local(rpos * tab[pair0], &s, &c);
            if (sign < 0) s = -s;
            const float o0 = x0 * c - x1 * s;
            const float o1 = x0 * s + x1 * c;
            vj_csa::sincosf_local(rpos * tab[pair0 + 1u], &s, &c);
            if (sign < 0) s = -s;
            const float o2 = x2 * c - x3 * s;
            const float o3 = x2 * s + x3 * c;
            volatile csa_gf32* vdst = srcw;
            vdst[base] = o0; vdst[base + 1u] = o1; vdst[base + 2u] = o2; vdst[base + 3u] = o3;
            x0 = o0; x1 = o1; x2 = o2; x3 = o3;
        }
        const uint32_t w01 = (uint32_t)vj_csa::f32_to_bf16(x0) | ((uint32_t)vj_csa::f32_to_bf16(x1) << 16);
        const uint32_t w23 = (uint32_t)vj_csa::f32_to_bf16(x2) | ((uint32_t)vj_csa::f32_to_bf16(x3) << 16);
        float amax = 0.0f;
        {
            float v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w01 & 0xffffu))); amax = v > amax ? v : amax;
            v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w01 >> 16))); amax = v > amax ? v : amax;
            v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w23 & 0xffffu))); amax = v > amax ? v : amax;
            v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w23 >> 16))); amax = v > amax ? v : amax;
        }
        float mm = __shfl_xor(amax, 1, 64); amax = mm > amax ? mm : amax;
        mm = __shfl_xor(amax, 2, 64); amax = mm > amax ? mm : amax;
        mm = __shfl_xor(amax, 4, 64); amax = mm > amax ? mm : amax;
        amax = amax > 1e-4f ? amax : 1e-4f;
        const uint32_t sb32 = vj_csa::f2u(amax * (1.0f / 448.0f));
        const int ce = (int)((sb32 >> 23) & 0xffu) - 127 + ((sb32 & 0x7fffffu) != 0u ? 1 : 0);
        const float sc = vj_csa::pow2i(ce), inv_sc = vj_csa::pow2i(-ce);
        const uint32_t slot = a.ring_slots ? pos % a.ring_slots : t;
        if (a.fmt == 0u) {
            float q = vj_csa::bf16_to_f32((uint16_t)(w01 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            uint32_t lo = (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc);
            q = vj_csa::bf16_to_f32((uint16_t)(w01 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            lo |= (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc) << 16;
            q = vj_csa::bf16_to_f32((uint16_t)(w23 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            uint32_t hi = (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc);
            q = vj_csa::bf16_to_f32((uint16_t)(w23 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            hi |= (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc) << 16;
            csa_gu16* d = (csa_gu16*)(uintptr_t)(ring_dst + (size_t)slot * a.D * 2u +
                                                 (size_t)(b * 32u + sub * 4u) * 2u);
            d[0] = (uint16_t)lo; d[1] = (uint16_t)(lo >> 16);
            d[2] = (uint16_t)hi; d[3] = (uint16_t)(hi >> 16);
        } else {
            float q = vj_csa::bf16_to_f32((uint16_t)(w01 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            uint32_t packed = (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q));
            q = vj_csa::bf16_to_f32((uint16_t)(w01 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            packed |= (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q)) << 8;
            q = vj_csa::bf16_to_f32((uint16_t)(w23 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            packed |= (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q)) << 16;
            q = vj_csa::bf16_to_f32((uint16_t)(w23 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            packed |= (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q)) << 24;
            const uint64_t row_va = ring_dst + (size_t)slot * (a.D + nb);
            csa_gu8* row = (csa_gu8*)(uintptr_t)row_va;
            const uint64_t d_va = row_va + b * 32u + sub * 4u;
            if ((d_va & 3u) == 0u) {
                *((csa_gu32*)(uintptr_t)d_va) = packed;
            } else {
                csa_gu8* d = (csa_gu8*)(uintptr_t)d_va;
                d[0] = (uint8_t)packed; d[1] = (uint8_t)(packed >> 8);
                d[2] = (uint8_t)(packed >> 16); d[3] = (uint8_t)(packed >> 24);
            }
            if (sub == 0u) row[a.D + b] = (uint8_t)(ce + 127);
        }
        __builtin_amdgcn_s_waitcnt(0);
        return;
    }
    uint32_t total = 0u;
    for (uint32_t t = 0u; t < n; ++t)
        if (t != ring_task && a.dim[t] >= 64u) total += a.rows[t] * 32u;
    const uint32_t step = rope_wgs * blockDim.x;
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < total; g += step) {
        uint32_t t = 0u, off = 0u;
        for (; t < n; ++t) {
            if (t == ring_task) continue;
            const uint32_t cnt = a.dim[t] >= 64u ? a.rows[t] * 32u : 0u;
            if (g < off + cnt) break;
            off += cnt;
        }
        if (t >= n) continue;
        const uint32_t local = g - off;
        const uint32_t r = local >> 5;
        const uint32_t pair = local & 31u;
        const uint32_t dim = a.dim[t];
        const size_t at = (size_t)r * dim + (dim - 64u) + 2u * pair;
        csa_gcf32* table = (csa_gcf32*)(uintptr_t)a.table[t];
        const float angle = (float)(pos_row + uint32_t(a.pos_delta[t])) * table[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        if (a.sign[t] < 0) s = -s;
        csa_gf32* x = (csa_gf32*)(uintptr_t)(a.x[t] + uint64_t(m) * a.x_stride[t]);
        const float x0 = x[at];
        const float x1 = x[at + 1u];
        x[at] = x0 * c - x1 * s;
        x[at + 1u] = x0 * s + x1 * c;
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif  // VJ_DS41_SLOT_ATTN_PART == 1
#else  // VJ_DS41_CSA_CPU_EMU: offline oracle mirror of the two slot kernels
extern "C" int vj_ds41_slot_cpu_csa_attn(const vjslot::SlotCsaArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows || a.wph == 0u || a.wph > vjds41verifyattn::kMaxWph) return 1;
    const auto row = vjslot_dev::slot_csa_row(a, m);
    if (a.wph == 1u) return static_cast<int>(vj_ds41_cpu_csa_attn(row));
    return static_cast<int>(vj_ds41_cpu_csa_attn_split(row, a.wph, nullptr));
}

// Per-row mirror of vj_ds41_slot_rope_m: each row maps to one scalar
// RopeRingFusedArgs invocation at its own slot position, ring slice, and
// packed-arena row stride.  Compare its bytes with the scalar kernel run
// directly on the same per-row descriptors.
extern "C" int vj_ds41_slot_cpu_rope_m(const vjslot::SlotRopeArgs& a) {
    if (!a.M || a.M > vjslot::kMaxRows || !a.n || a.n > vjds41spec::kRopeMultiMax || a.ring_task >= a.n)
        return 1;
    for (uint32_t m = 0u; m < a.M; ++m) {
        vjds41spec::RopeRingFusedArgs r{};
        r.rope.n = a.n;
        r.ring_task = a.ring_task;
        r.ring_slots = a.ring_slots;
        r.D = a.D;
        r.fmt = a.fmt;
        r.m = 1u;
        r.start_pos = a.pos[m];
        const uint32_t sid = (a.slot_packed >> (4u * m)) & 15u;
        r.ring_dst = a.ring_dst_base + uint64_t(sid) * a.ring_dst_stride;
        for (uint32_t t = 0u; t < a.n; ++t) {
            r.rope.x[t] = a.x[t] + uint64_t(m) * a.x_stride[t];
            r.rope.table[t] = a.table[t];
            r.rope.rows[t] = a.rows[t];
            r.rope.dim[t] = a.dim[t];
            r.rope.pos[t] = a.pos[m] + static_cast<uint32_t>(a.pos_delta[t]);
            r.rope.sign[t] = a.sign[t];
        }
        if (vj_ds41_cpu_rope_ring_fused(r) != 0) return 1;
    }
    return 0;
}
#endif
