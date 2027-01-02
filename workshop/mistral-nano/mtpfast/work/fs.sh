cd ${1:-/srv/dev-bulk/builds/m5n/mtpfast/work/t1}; P=/srv/dev-bulk/builds/m5n/mtpfast/src/tests/m5n_fast_emu/fma_shapes.py; D=${2:-3}
c(){ echo "== $2"; python3 $P $1 $2 $D | cut -c1-260; }
c vj_m5n_stage1.co:vj_m5n_stage1 vj_m5n_multi.co:vj_m5n_stage1_m
c vj_m5n_stage1.co:vj_m5n_stage1 vj_m5n_stage1_m.co:vj_m5n_stage1_fast_m
S=vj_m5n_set.co:vj_m5n_gemv_set,vj_gemv_q8_fused.co:vj_gemv_q8_fused,vj_gemv_q8_fused.co:vj_gemv_q8_fused_hnorm,vj_m5n_stage1.co:vj_m5n_stage1
for m in 2 3 4; do c $S vj_m5n_gemv_m.co:vj_m5n_gemv_set_fast_m$m; done
for m in 2 4; do c vj_m5n_stage2.co:vj_m5n_stage2 vj_m5n_overlap_m.co:vj_m5n_stage2_fast_m$m; c vj_m5n_overlap.co:vj_m5n_up_lat,vj_m5n_ar_mix.co:vj_m5n_ar_mix vj_m5n_overlap_m.co:vj_m5n_up_lat_fast_m$m; done
c vj_m5n_overlap.co:vj_m5n_down_mix,vj_m5n_ar_mix.co:vj_m5n_ar_mix vj_m5n_overlap_m.co:vj_m5n_down_mix_fast_m
c vj_m5n_ar_mix.co:vj_m5n_ar_mix vj_m5n_overlap_m.co:vj_m5n_ar_mix_fast_m
c vj_m5n_glue.co:vj_m5n_write_mix vj_m5n_overlap_m.co:vj_m5n_write_mix_fast_m
c vj_m5n_attn.co:vj_m5n_attn_merge vj_m5n_overlap_m.co:vj_m5n_attn_merge_q8
c vj_gemv_q8_fused.co:vj_gemv_q8_fused vj_m5n_draft_head.co:vj_m5n_draft_rerank_q8
