#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp CCACHE_DISABLE=1 OMP_NUM_THREADS=2
ulimit -c 0
unset VJ_ALLOW_GPU VJ_AQL_VERIFY_BAR0_AGENT VJ_DS41_VERIFY_ZERO_HOST VJ_DS41_VERIFY_ONE_SUBMIT VJ_DS41_VERIFY_COMBINE_V5 VJ_DS41_VERIFY_COMPACT_SEED VJ_DS41_SHARD_ENGRAM_KV
exec 9<../locks/compile_1.lock
flock 9
nice -n15 cmake -S snapshot -B cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER_LAUNCHER= -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG'
nice -n15 cmake --build cpu -j2 --target vj_hsaco_gate vj_isa_scan test_w71_verify_seed_bf16_cpu test_w71_verify_bar0_agent_cpu test_ds41_verify_vs_m1_parity test_ds41_verify_compact_cpu test_ds41_verify_ar_v5_cpu test_ds41_verify_batch_attn test_w72_verify_wins_cpu test_ds41_verify_ar_post_split test_ds41_verify_zero_host_cpu test_ds41_verify_csa_ar_sol_cpu
nice -n15 g++ -std=c++17 -O1 -DNDEBUG -DVEGAJET_VULKAN=0 -ffp-contract=off -fopenmp -Icpu/generated -Isnapshot -Isnapshot/include probe.cpp -Wl,--start-group cpu/libvegajet_models.a cpu/libvegajet_core.a cpu/libvj_planner.a -Wl,--end-group -ldl -pthread -o tmp/probe
flock -u 9
ctest --test-dir cpu --output-on-failure -R '^test_(ds41_verify_(compact_cpu|ar_post_split|ar_v5_cpu|vs_m1_parity|csa_ar_sol_cpu|zero_host_cpu|template_cache)|w72_verify_wins_cpu|w71_verify_(bar0_agent|seed_bf16)_cpu)$'
for m in 4 6;do bash run.sh $m base; done
export VJ_AQL_VERIFY_BAR0_AGENT=1 VJ_DS41_VERIFY_ZERO_HOST=1
for m in 4 6;do bash run.sh $m armed; done
export VJ_DS41_VERIFY_ONE_SUBMIT=1 VJ_DS41_VERIFY_COMBINE_V5=1 VJ_DS41_VERIFY_COMPACT_SEED=1
for m in 4 6;do bash run.sh $m after; done
export VJ_DS41_SHARD_ENGRAM_KV=0
for m in 4 6;do bash run.sh $m replicated; done
python3 -B audit.py >logs/audit
rg 'match|PASS' logs/audit
(cd snapshot && bash tools/privacy_audit.sh)
