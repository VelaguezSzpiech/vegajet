#!/usr/bin/env bash
set -eu
export TMPDIR=$PWD/tmp VJ_ALLOW_GPU=0 CCACHE_DISABLE=1 PATH="/srv/dev-bulk/vj-ds41-swarm/bin:$PATH"
export OMP_NUM_THREADS=2
nice -n 15 flock -s ../locks/compile_1.lock true
nice -n 15 flock ../locks/compile_1.lock cmake --build build -j2 --target test_spec_cascade test_ds41_dspark_e2e test_ds41_dspark_lowering test_ds41_dspark_fast_draft test_ds41_dspark_ultra_v2_cpu test_ds41_dspark_ultra_v3_cpu test_ds41_dspark_weight_upload test_ds41_dspark_cascade test_ds41_verify_sol_v2_cpu test_ds41_verify_vs_m1_parity test_ds41_verify_zero_host_cpu test_dspark_shortlist test_dfly2_ref
