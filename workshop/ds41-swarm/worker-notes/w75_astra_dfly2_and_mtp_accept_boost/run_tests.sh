#!/usr/bin/env bash
set -eu
export TMPDIR=$PWD/tmp VJ_ALLOW_GPU=0 OMP_NUM_THREADS=2 DFLY2_TEST_DIR=$MNT/ai-active/models/tencent/hy4-flash-DFly2-B6
nice -n 15 ctest --test-dir build -j1 --output-on-failure --no-tests=error -R '^test_(ds41_dspark_(e2e|lowering|fast_draft|ultra_v[23]_(cpu|bind)|shard_v3|shortlist_e2e|weight_upload|cascade|dloop_cpu|mri_mock)|dspark_shortlist|spec_cascade|dfly2_ref|ds41_verify_(sol_v2_cpu|vs_m1_parity|zero_host_cpu))$'
