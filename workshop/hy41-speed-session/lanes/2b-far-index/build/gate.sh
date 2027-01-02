#!/bin/bash
set -eu
export TMPDIR="$PWD/build" VEGAJET_ROCM_PATH=/opt/rocm PATH=/opt/rocm/llvm/bin:$PATH
g++ -std=c++20 -O1 -Isource -Isource/include -Ibuild/generated source/tools/hsaco_gate_main.cpp source/core/grid_planner.cpp build/hsaco_gate.o -pthread -o build/vj_hsaco_gate
g++ -std=c++20 -O1 -Isource -Isource/include -Ibuild/generated source/tools/vj_isa_scan_main.cpp source/core/hsaco_isa_scan.cpp -pthread -o build/vj_isa_scan
printf '%s\n' vj_hy41_far_store_indep=240 vj_hy41_far_pack_indep=88 vj_hy41_stripe_scan_indep=152 vj_hy41_far_merge_indep=80 vj_hy41_far_gather_indep=144 >build/abi
python3 -B source/tools/vj_strict_gate.py --gate-bin-dir build --max-vgpr 40 --max-lds 12288 --require-abi-set --kernarg-map build/abi build/vj_hy41_indep_far.hsaco
