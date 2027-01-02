#!/bin/bash
# run4.sh N [O]: FFN list at 32 tokens, then everything at N tokens; the first failure ends the job
O=${2:-/srv/dev-bulk/builds/hy41/prefill/v4}; K="$O/vj_hy41_prefill_gemm.hsaco $O/vj_hy41_prefill_expert.hsaco $O/vj_hy41_prefill_moe.hsaco"; N=$1
$O/ffn_probe 32 30 $K && $O/ffn_probe $N 30 $K && $O/ffn_probe $N 15 $K && $O/ffn_probe $N 20 $K && $O/gemm_probe $O/vj_hy41_prefill_gemm.hsaco $N && $O/expert_probe $O/vj_hy41_prefill_expert.hsaco $N
