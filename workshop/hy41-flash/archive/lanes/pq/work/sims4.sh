V=/srv/dev-bulk/builds/hy41/pq/v3; O5=/srv/dev-bulk/builds/hy41/prefill/v5
until grep -q krc= build_expert.log; do sleep 2; done
./sim.sh sim3_ffn128.log $V/hy41_prefill_ffn_probe 128 30 $V/../v2/vj_hy41_pq_gemm.hsaco $V/vj_hy41_pq_expert.hsaco $O5/vj_hy41_prefill_expert.hsaco $O5/vj_hy41_prefill_moe.hsaco
