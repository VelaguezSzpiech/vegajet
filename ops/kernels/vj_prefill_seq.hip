// SPDX-License-Identifier: AGPL-3.0-only
// Batched-prefill sequence code object: the attention mixer and the GDN mixer in one standalone .hsaco.
//
//  * vj_prefill_gqa_fa2       16:1 GQA head-packed FlashAttention-2 (online softmax, Br = 16 rows per WG,
//                             Bc = 32 keys, INT8 K/V with FP32 block scales). G = n_q_local / n_kv_local = 16.
//  * vj_prefill_gdn_128wg     chunked WY / Neumann GDN prefill, one head split over 4 WGs by value columns
//                             (nv * 4 = 128 WGs for nv = 32), C = 16.
//  * vj_prefill_gdn_128wg_normq  deferred gated RMSNorm + block-32 quant for the same GDN output.
//
// The sources are the sealed headers used by vj_prefill_fa2.hip and vj_prefill_gdn.hip; this object exists so a
// prefill step can load one sequence module instead of two. Host launch geometry (including the dual Split-K
// planner for skinny projections) lives in core/launch_planner.hpp. Default-off runtime gates:
// VEGAJET_DUAL_SPLITK for the planner, VEGAJET_PREFILL_W4A8 for the dense W4A8 GEMM.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

// The runtime keeps one kernel per name, so this object exports its own names (seq_*) instead of shadowing the
// kernels of vj_prefill_fa2.hsaco / vj_prefill_gdn.hsaco.
#define vj_prefill_gqa_fa2         vj_prefill_seq_fa2
#define vj_prefill_gdn_128wg       vj_prefill_seq_gdn
#define vj_prefill_gdn_128wg_normq vj_prefill_seq_gdn_normq
#include "vj_prefill_gqa_fa2.hiph"
#include "vj_prefill_gdn_128wg.hiph"
#undef vj_prefill_gqa_fa2
#undef vj_prefill_gdn_128wg
#undef vj_prefill_gdn_128wg_normq
