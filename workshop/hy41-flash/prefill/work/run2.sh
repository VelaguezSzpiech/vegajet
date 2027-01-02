#!/bin/bash
O=/srv/dev-bulk/builds/hy41/prefill/v3; $O/gemm_probe $O/vj_hy41_prefill_gemm.hsaco $1; a=$?; $O/expert_probe $O/vj_hy41_prefill_expert.hsaco $1; b=$?; exit $((a | b))
