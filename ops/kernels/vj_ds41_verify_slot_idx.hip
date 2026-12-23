// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_MULTISLOT_BATCH_OPT=1: slot-aware batched compressor/indexer
// wrappers.  Compiling vj_ds41_csa.hip with VJ_DS41_CSA_PART=7 exposes the
// scalar device bodies (pool/fp4/idx_score/idx_select) as force-inlined
// functions; these wrappers call the identical bodies with per-row slot
// bases and absolute positions.  gridDim.y = M packed root rows.
#ifndef VJ_DS41_CSA_PART
#define VJ_DS41_CSA_PART 7
#endif
#ifndef VJ_DS41_CSA_SLOT_BUILD
#define VJ_DS41_CSA_SLOT_BUILD 1
#endif
#ifndef VJ_DS41_SLOT_BASE_INCLUDED
#define VJ_DS41_SLOT_BASE_INCLUDED 1
#include "ops/kernels/vj_ds41_csa.hip"
#endif
#include "ops/kernels/vj_ds41_slot_batch.hpp"
#ifndef VJ_DS41_SLOT_IDX_PART
#define VJ_DS41_SLOT_IDX_PART 0
#endif

#ifndef VJ_DS41_CSA_CPU_EMU
// vj_ds41_ikey_mx4.hip exposes its bodies in an anonymous namespace when
// VJ_IKEY_TREE is defined (the global scalar kernels are compiled out).
#define VJ_IKEY_TREE 1
#include "ops/kernels/vj_ds41_ikey_mx4.hip"

namespace vjslot_dev {
template <class T> __device__ __forceinline__ T* slot_idx_ptr(uint64_t va) {
    using Global = T __attribute__((address_space(1)))*;
    return (T*)reinterpret_cast<Global>(va);
}
__device__ __forceinline__ uint64_t token_row(const vjslot::SlotIdxArgs& a, uint32_t f, uint32_t m) {
    return a.rows.base[f] + uint64_t(a.slot[m]) * a.slot_stride[f] + uint64_t(m) * a.rows.stride[f];
}
__device__ __forceinline__ uint64_t persistent_row(const vjslot::SlotIdxArgs& a, uint32_t f, uint32_t m) {
    return a.rows.base[f] + uint64_t(a.slot[m]) * a.slot_stride[f];
}
__device__ __forceinline__ uint32_t visible(const vjslot::SlotIdxArgs& a, uint32_t m) {
    const uint32_t r = a.rows.ratio;
    return r ? (a.pos[m] + 1u) / r : 0u;
}
}  // namespace vjslot_dev

#if VJ_DS41_SLOT_IDX_PART == 0
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_slot_pool_m(vjslot::SlotIdxArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= vjslot::kMaxRows) return;
    const float* value = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 0, m));
    const float* gate = a.rows.base[1] ? vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 1, m)) : nullptr;
    const float* norm = vjslot_dev::slot_idx_ptr<const float>(a.rows.base[2]);
    float* pool = vjslot_dev::slot_idx_ptr<float>(vjslot_dev::persistent_row(a, 3, m));
    float* lat = vjslot_dev::slot_idx_ptr<float>(vjslot_dev::token_row(a, 4, m));
    const uint32_t dim = a.rows.param[0], ratio = a.rows.param[1];
    const float eps = __builtin_bit_cast(float, a.rows.param[2]);
    vj_ds41_pool(value, gate, norm, pool, lat, a.pos[m], ratio, dim, eps);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_slot_fp4_row_fast_m(vjslot::SlotIdxArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= vjslot::kMaxRows) return;
    const float* src = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 0, m));
    uint64_t dst_va = vjslot_dev::persistent_row(a, 1, m);
    if (a.rows.ratio)
        dst_va += uint64_t(a.pos[m] / a.rows.ratio) * a.rows.stride[1];
    else
        dst_va += uint64_t(m) * a.rows.stride[1];
    vj_ds41_fp4_row_fast(src, vjslot_dev::slot_idx_ptr<void>(dst_va),
                         a.rows.param[0], a.rows.param[1], a.rows.param[2], a.rows.param[3]);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_slot_ikey_mx4_write_m(vjslot::SlotIdxArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= vjslot::kMaxRows) return;
    const float* src = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 0, m));
    uint64_t dst_va = vjslot_dev::persistent_row(a, 1, m);
    if (a.rows.ratio)
        dst_va += uint64_t(a.pos[m] / a.rows.ratio) * a.rows.stride[1];
    else
        dst_va += uint64_t(m) * a.rows.stride[1];
    ikey_mx4_write_body(src, vjslot_dev::slot_idx_ptr<uint8_t>(dst_va),
                        a.rows.param[0], a.rows.param[1], a.rows.param[2], a.rows.param[3],
                        blockIdx.x * blockDim.x + threadIdx.x);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_slot_idx_score_m(vjslot::SlotIdxArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= vjslot::kMaxRows) return;
    const float* iq = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 0, m));
    const float* ikey = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::persistent_row(a, 1, m));
    const float* iw = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 2, m));
    float* score = vjslot_dev::slot_idx_ptr<float>(vjslot_dev::token_row(a, 3, m));
    vj_ds41_idx_score(iq, ikey, iw, score, vjslot_dev::visible(a, m),
                      a.rows.param[0], a.rows.param[1]);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_slot_idx_score_mx4_m(vjslot::SlotIdxArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= vjslot::kMaxRows) return;
    const float* iq = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 0, m));
    const uint32_t* ikey = vjslot_dev::slot_idx_ptr<const uint32_t>(vjslot_dev::persistent_row(a, 1, m));
    const float* iw = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 2, m));
    float* score = vjslot_dev::slot_idx_ptr<float>(vjslot_dev::token_row(a, 3, m));
    idx_score_mx4_body(iq, ikey, iw, score, vjslot_dev::visible(a, m),
                       a.rows.param[0], a.rows.param[1], blockIdx.x);
    __builtin_amdgcn_s_waitcnt(0);
}

#endif  // VJ_DS41_SLOT_IDX_PART == 0

#if VJ_DS41_SLOT_IDX_PART == 1
extern "C" __global__ __launch_bounds__(256)
void vj_ds41_slot_idx_select_fast_m(vjslot::SlotIdxArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= vjslot::kMaxRows) return;
    const float* score = vjslot_dev::slot_idx_ptr<const float>(vjslot_dev::token_row(a, 0, m));
    int32_t* sel = vjslot_dev::slot_idx_ptr<int32_t>(vjslot_dev::token_row(a, 1, m));
    uint8_t* mask = a.rows.base[2] ? vjslot_dev::slot_idx_ptr<uint8_t>(vjslot_dev::token_row(a, 2, m)) : nullptr;
    vj_ds41_idx_select_fast(score, sel, mask, vjslot_dev::visible(a, m),
                            a.rows.param[1], a.rows.param[2], a.rows.param[3]);
    __builtin_amdgcn_s_waitcnt(0);
}

#endif  // VJ_DS41_SLOT_IDX_PART == 1
#else  // VJ_DS41_CSA_CPU_EMU: offline oracle mirrors of the six slot wrappers
namespace vjslot_cpu {
inline uint64_t token_row(const vjslot::SlotIdxArgs& a, uint32_t f, uint32_t m) {
    return a.rows.base[f] + uint64_t(a.slot[m]) * a.slot_stride[f] + uint64_t(m) * a.rows.stride[f];
}
inline uint64_t persistent_row(const vjslot::SlotIdxArgs& a, uint32_t f, uint32_t m) {
    return a.rows.base[f] + uint64_t(a.slot[m]) * a.slot_stride[f];
}
inline uint32_t visible(const vjslot::SlotIdxArgs& a, uint32_t m) {
    return a.rows.ratio ? (a.pos[m] + 1u) / a.rows.ratio : 0u;
}
}  // namespace vjslot_cpu

extern "C" void vj_ds41_slot_cpu_pool(const vjslot::SlotIdxArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows) return;
    const float* value = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 0, m);
    const float* gate = a.rows.base[1] ? (const float*)(uintptr_t)vjslot_cpu::token_row(a, 1, m) : nullptr;
    const float* norm = (const float*)(uintptr_t)a.rows.base[2];
    float* pool = (float*)(uintptr_t)vjslot_cpu::persistent_row(a, 3, m);
    float* lat = (float*)(uintptr_t)vjslot_cpu::token_row(a, 4, m);
    const float eps = __builtin_bit_cast(float, a.rows.param[2]);
    vj_ds41_cpu_pool(value, gate, norm, pool, lat, a.pos[m], a.rows.param[1], a.rows.param[0], eps);
}

extern "C" void vj_ds41_slot_cpu_fp4_row_fast(const vjslot::SlotIdxArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows) return;
    const float* src = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 0, m);
    uint64_t dst_va = vjslot_cpu::persistent_row(a, 1, m);
    if (a.rows.ratio) dst_va += uint64_t(a.pos[m] / a.rows.ratio) * a.rows.stride[1];
    else dst_va += uint64_t(m) * a.rows.stride[1];
    vj_ds41_cpu_fp4_row_fast(src, (void*)(uintptr_t)dst_va, a.rows.param[0], a.rows.param[1],
                             a.rows.param[2], a.rows.param[3]);
}

extern "C" void vj_ds41_slot_cpu_ikey_mx4_write(const vjslot::SlotIdxArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows) return;
    const float* src = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 0, m);
    uint64_t dst_va = vjslot_cpu::persistent_row(a, 1, m);
    if (a.rows.ratio) dst_va += uint64_t(a.pos[m] / a.rows.ratio) * a.rows.stride[1];
    else dst_va += uint64_t(m) * a.rows.stride[1];
    // vj_ds41_cpu_fp4_row mode 2 is the packed MXFP4 key image (same bytes as ikey_mx4_write_body).
    vj_ds41_cpu_fp4_row(src, (void*)(uintptr_t)dst_va, a.rows.param[0], a.rows.param[1],
                        a.rows.param[2], a.rows.param[3]);
}

extern "C" void vj_ds41_slot_cpu_idx_score(const vjslot::SlotIdxArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows) return;
    const float* iq = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 0, m);
    const float* ikey = (const float*)(uintptr_t)vjslot_cpu::persistent_row(a, 1, m);
    const float* iw = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 2, m);
    float* score = (float*)(uintptr_t)vjslot_cpu::token_row(a, 3, m);
    vj_ds41_cpu_idx_score(iq, ikey, iw, score, vjslot_cpu::visible(a, m), a.rows.param[0], a.rows.param[1]);
}

extern "C" void vj_ds41_slot_cpu_idx_score_mx4(const vjslot::SlotIdxArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows) return;
    const float* iq = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 0, m);
    const uint8_t* ikey = (const uint8_t*)(uintptr_t)vjslot_cpu::persistent_row(a, 1, m);
    const float* iw = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 2, m);
    float* score = (float*)(uintptr_t)vjslot_cpu::token_row(a, 3, m);
    vj_ds41_cpu_idx_score_mx4(iq, ikey, iw, score, vjslot_cpu::visible(a, m), a.rows.param[0], a.rows.param[1]);
}

extern "C" void vj_ds41_slot_cpu_idx_select_fast(const vjslot::SlotIdxArgs& a, uint32_t m) {
    if (m >= vjslot::kMaxRows) return;
    const float* score = (const float*)(uintptr_t)vjslot_cpu::token_row(a, 0, m);
    int32_t* sel = (int32_t*)(uintptr_t)vjslot_cpu::token_row(a, 1, m);
    uint8_t* mask = a.rows.base[2] ? (uint8_t*)(uintptr_t)vjslot_cpu::token_row(a, 2, m) : nullptr;
    vj_ds41_cpu_idx_select_fast(score, sel, mask, vjslot_cpu::visible(a, m),
                                a.rows.param[1], a.rows.param[2], a.rows.param[3]);
}
#endif
