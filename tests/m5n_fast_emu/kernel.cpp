// SPDX-License-Identifier: AGPL-3.0-only
// One kernel file (KERNEL_FILE) as a shared library: run_<kernel>(args, gx, gy, block). Built once per file, since the
// files set different macros for the bodies they share.
#define M5N_EMU 1
#define VJ_M5N_GDP_CPU_EMU 1
#define VJ_GDP_DEV inline
#define VJ_GDP_SHARED static
#include <hip/hip_runtime.h>
#ifndef __HIP_MEMORY_SCOPE_AGENT
#define __HIP_MEMORY_SCOPE_AGENT 0
#endif
#define __hip_atomic_fetch_add(p, v, order, scope) __atomic_fetch_add(p, v, order)
#include KERNEL_FILE
template <class A>
void run_as(void (*k)(A), const void* a, uint32_t gx, uint32_t gy, uint32_t block) {
    emu::g_kernarg = a;
    emu::launch(gx, gy, 1, block, [&] { k(*static_cast<const std::remove_const_t<A>*>(a)); });
}
#define RUN(k) extern "C" void run_##k(const void* a, uint32_t gx, uint32_t gy, uint32_t block) { run_as(k, a, gx, gy, block); }
#if defined(T_set)
RUN(vj_m5n_gemv_set)
#elif defined(T_stage1)
RUN(vj_m5n_stage1)
#elif defined(T_stage2)
RUN(vj_m5n_stage2)
#elif defined(T_overlap)
RUN(vj_m5n_down_mix) RUN(vj_m5n_up_lat)
#elif defined(T_ar_mix)
RUN(vj_m5n_ar_mix)
#elif defined(T_glue)
RUN(vj_m5n_write_mix)
#elif defined(T_attn)
RUN(vj_m5n_layernorm) RUN(vj_m5n_kv_append) RUN(vj_m5n_attn_q) RUN(vj_m5n_idx_prep) RUN(vj_m5n_idx_score)
RUN(vj_m5n_idx_select) RUN(vj_m5n_attn_chunk) RUN(vj_m5n_attn_merge)
#elif defined(T_gemv)
RUN(vj_gemv_q8_fused)
struct HNormKA { GemvQ8FusedKA a; uint64_t onorm; };
extern "C" void run_vj_gemv_q8_fused_hnorm(const void* p, uint32_t gx, uint32_t gy, uint32_t block) {
    const auto* k = static_cast<const HNormKA*>(p);
    emu::launch(gx, gy, 1, block, [&] { vj_gemv_q8_fused_hnorm(k->a, k->onorm); });
}
#elif defined(T_gemv_m)
RUN(vj_m5n_gemv_set_fast_m2) RUN(vj_m5n_gemv_set_fast_m3) RUN(vj_m5n_gemv_set_fast_m4)
#elif defined(T_gemv_m8)
RUN(vj_m5n_gemv_set_fast_m6) RUN(vj_m5n_gemv_set_fast_m8)
#elif defined(T_lanes)
RUN(vj_m5n_stage1_lanes) RUN(vj_m5n_stage2_lanes_m4) RUN(vj_m5n_stage2_lanes_m8) RUN(vj_m5n_up_lat_fast_m8)
RUN(vj_m5n_idx_score_lanes) RUN(vj_m5n_idx_select_lanes) RUN(vj_m5n_attn_chunk_lanes) RUN(vj_m5n_attn_merge_lanes)
#elif defined(T_wide)
RUN(vj_m5n_up_lat_wide_m4) RUN(vj_m5n_stage1_lanes_quick)
#elif defined(T_rows8)
RUN(vj_m5n_up_lat_wide_m6) RUN(vj_m5n_up_lat_wide_m8)
#elif defined(T_split8)
RUN(vj_m5n_stage1_lanes_split) RUN(vj_m5n_gemv_set_split_m5) RUN(vj_m5n_gemv_set_split_m6) RUN(vj_m5n_gemv_set_split_m7) RUN(vj_m5n_gemv_set_split_m8)
#elif defined(T_stage1_quick)
RUN(vj_m5n_stage1_quick)
#elif defined(T_up_wide1)
RUN(vj_m5n_up_lat_wide_m1)
#elif defined(T_stage1_m)
RUN(vj_m5n_stage1_fast_m)
#elif defined(T_overlap_m)
RUN(vj_m5n_down_mix_fast_m) RUN(vj_m5n_ar_mix_fast_m) RUN(vj_m5n_write_mix_fast_m)
RUN(vj_m5n_up_lat_fast_m2) RUN(vj_m5n_up_lat_fast_m4) RUN(vj_m5n_stage2_fast_m2) RUN(vj_m5n_stage2_fast_m4)
RUN(vj_m5n_attn_merge_q8)
#elif defined(T_draft_head)
RUN(vj_m5n_draft_pack_1bit) RUN(vj_m5n_draft_1bit_screen) RUN(vj_m5n_draft_rerank_q8) RUN(vj_m5n_draft_cand_top2)
#endif
