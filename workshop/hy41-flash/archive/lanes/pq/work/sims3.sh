V=/srv/dev-bulk/builds/hy41/pq/v3; O5=/srv/dev-bulk/builds/hy41/prefill/v5
until grep -q prc= build_probe4.log; do sleep 2; done
K="$V/../v2/vj_hy41_pq_gemm.hsaco $V/vj_hy41_pq_expert.hsaco $O5/vj_hy41_prefill_expert.hsaco $O5/vj_hy41_prefill_moe.hsaco $O5/vj_hy41_prefill_gemm.hsaco"
SUMMARY=/srv/dev/projects/hy41-flash/pq/work/ffn128_new.json ./sim.sh sim3_ffn128_new.log $V/hy41_prefill_ffn_probe 128 30 $K
HY_OLD_PRODUCTS=1 SUMMARY=/srv/dev/projects/hy41-flash/pq/work/ffn128_base.json ./sim.sh sim3_ffn128_base.log $V/hy41_prefill_ffn_probe 128 30 $K
L="$V/../v2/vj_hy41_pq_gemm.hsaco $V/../vj_hy41_prefill_attn.hsaco $O5/vj_hy41_prefill_gemm.hsaco"
SUMMARY=/srv/dev/projects/hy41-flash/pq/work/layer128_new.json ./sim.sh sim3_layer128_new.log $V/hy41_prefill_layer_probe 128 $L
HY_OLD_PRODUCTS=1 SUMMARY=/srv/dev/projects/hy41-flash/pq/work/layer128_base.json ./sim.sh sim3_layer128_base.log $V/hy41_prefill_layer_probe 128 $O5/vj_hy41_prefill_attn.hsaco $O5/vj_hy41_prefill_gemm.hsaco
