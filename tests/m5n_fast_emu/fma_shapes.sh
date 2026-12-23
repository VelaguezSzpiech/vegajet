#!/bin/sh
# fma_shapes.sh KERNELDIR: how hipcc fused the sums of the fast verify kernels, against the one-token kernels (.co files of
# tools/m5n/build_engine.sh). Lists the shapes that only the fast kernels have; read them: a shape is harmless when it only
# differs in a constant, a kernel argument, an unrolled loop's first terms or where a value was loaded from.
p=$(cd "$(dirname "$0")" && pwd)/fma_shapes.py; cd "$1"
c() { echo "== $2"; python3 -B "$p" "$1" "$2" 3 | cut -c1-240; }
one=vj_m5n_set.co:vj_m5n_gemv_set,vj_gemv_q8_fused.co:vj_gemv_q8_fused,vj_gemv_q8_fused.co:vj_gemv_q8_fused_hnorm,vj_m5n_stage1.co:vj_m5n_stage1
mix=vj_m5n_overlap.co:vj_m5n_down_mix,vj_m5n_ar_mix.co:vj_m5n_ar_mix
c vj_m5n_stage1.co:vj_m5n_stage1 vj_m5n_multi.co:vj_m5n_stage1_m  # the control: known to match on the cards
c vj_m5n_stage1.co:vj_m5n_stage1 vj_m5n_stage1_m.co:vj_m5n_stage1_fast_m
for m in 2 3 4; do c $one vj_m5n_gemv_m.co:vj_m5n_gemv_set_fast_m$m; done
for m in 2 4; do
    c vj_m5n_stage2.co:vj_m5n_stage2 vj_m5n_overlap_m.co:vj_m5n_stage2_fast_m$m
    c vj_m5n_overlap.co:vj_m5n_up_lat,vj_m5n_ar_mix.co:vj_m5n_ar_mix,vj_m5n_stage2.co:vj_m5n_stage2 vj_m5n_overlap_m2.co:vj_m5n_up_lat_fast_m$m
done
c $mix vj_m5n_overlap_m.co:vj_m5n_down_mix_fast_m
c $mix vj_m5n_overlap_m.co:vj_m5n_ar_mix_fast_m
c vj_m5n_glue.co:vj_m5n_write_mix vj_m5n_overlap_m.co:vj_m5n_write_mix_fast_m
c vj_m5n_attn.co:vj_m5n_attn_merge,vj_gemv_q8_fused.co:vj_gemv_q8_fused vj_m5n_overlap_m.co:vj_m5n_attn_merge_q8
c vj_gemv_q8_fused.co:vj_gemv_q8_fused vj_m5n_draft_head.co:vj_m5n_draft_rerank_q8
# steps over several chats
for m in 6 8; do c $one vj_m5n_gemv_m8.co:vj_m5n_gemv_set_fast_m$m; done
c vj_m5n_stage1.co:vj_m5n_stage1 vj_m5n_lanes.co:vj_m5n_stage1_lanes
for m in 4 8; do c vj_m5n_stage2.co:vj_m5n_stage2 vj_m5n_lanes2.co:vj_m5n_stage2_lanes_m$m; done
c vj_m5n_overlap.co:vj_m5n_up_lat,vj_m5n_ar_mix.co:vj_m5n_ar_mix,vj_m5n_stage2.co:vj_m5n_stage2 vj_m5n_lanes.co:vj_m5n_up_lat_fast_m8
# the other launch shapes (--step-opts), against the kernels they stand in for
c vj_m5n_lanes.co:vj_m5n_stage1_lanes vj_m5n_wide.co:vj_m5n_stage1_lanes_quick
c vj_m5n_overlap_m2.co:vj_m5n_up_lat_fast_m4 vj_m5n_wide.co:vj_m5n_up_lat_wide_m4
for m in 6 8; do c vj_m5n_lanes.co:vj_m5n_up_lat_fast_m8 vj_m5n_rows8.co:vj_m5n_up_lat_wide_m$m; done
for m in 5 6 7 8; do c vj_m5n_gemv_m8.co:vj_m5n_gemv_set_fast_m8,vj_m5n_gemv_m.co:vj_m5n_gemv_set_fast_m4 vj_m5n_split8.co:vj_m5n_gemv_set_split_m$m; done
c vj_m5n_wide.co:vj_m5n_stage1_lanes_quick vj_m5n_split8.co:vj_m5n_stage1_lanes_split
c vj_m5n_stage1.co:vj_m5n_stage1,vj_m5n_wide.co:vj_m5n_stage1_lanes_quick vj_m5n_stage1_quick.co:vj_m5n_stage1_quick
c vj_m5n_overlap.co:vj_m5n_up_lat,vj_m5n_wide.co:vj_m5n_up_lat_wide_m4 vj_m5n_up_wide1.co:vj_m5n_up_lat_wide_m1
# prefill products with 16-byte LDS reads
c vj_m5n_gemm_q8.co:vj_m5n_gemm_q8_32x32 vj_m5n_gemm_q8_wide.co:vj_m5n_gemm_q8_wide
c vj_m5n_gemm_q8.co:vj_m5n_gemm_q8_32x32_sk vj_m5n_gemm_q8_wide.co:vj_m5n_gemm_q8_wide_sk
c vj_m5n_gemm_q8.co:vj_m5n_router_gemm_bf16_sk4 vj_m5n_gemm_q8_wide.co:vj_m5n_router_gemm_wide
for k in idx_score idx_select; do c vj_m5n_attn.co:vj_m5n_$k vj_m5n_lanes.co:vj_m5n_${k}_lanes; done
c vj_m5n_attn.co:vj_m5n_attn_chunk,vj_m5n_attn_down.co:vj_m5n_attn_down vj_m5n_lanes.co:vj_m5n_attn_chunk_lanes
c vj_m5n_attn.co:vj_m5n_attn_merge,vj_gemv_q8_fused.co:vj_gemv_q8_fused vj_m5n_lanes.co:vj_m5n_attn_merge_lanes
