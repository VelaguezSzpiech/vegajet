V=/srv/dev-bulk/builds/hy41/pq/v2; O5=/srv/dev-bulk/builds/hy41/prefill/v5; G=/srv/dev-bulk/builds/hy41/prefill/dot4/sim_mod/vj_hy41_prefill_gemm.hsaco
./sim.sh sim2_5632.log $V/hy41_pq_gemm_probe $G $V/vj_hy41_pq_gemm.hsaco 5632 3072 64 720 960 fd
./sim.sh sim2_layer128.log $V/hy41_prefill_layer_probe 128 $V/vj_hy41_pq_gemm.hsaco $O5/vj_hy41_prefill_attn.hsaco $O5/vj_hy41_prefill_gemm.hsaco
