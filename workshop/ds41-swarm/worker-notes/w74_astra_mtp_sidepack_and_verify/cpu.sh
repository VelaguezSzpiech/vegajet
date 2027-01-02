#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
R=$PWD/../repo
B=$R/build-gpu
exec 9<../locks/compile_1.lock
flock 9
cxx=(nice -n15 g++ -std=c++17 -O1 -fopenmp -Isrc -I$B/generated -I$R -I$R/include)
libs=(-Wl,--start-group $B/libvegajet_models.a $B/libvegajet_core.a $B/libvj_planner.a -Wl,--end-group -ldl -pthread)
if [[ ${1:-} == build ]]; then
 "${cxx[@]}" -c src/core/vm_weight_upload.cpp -o tmp/upload.o
 "${cxx[@]}" src/tools/vj_fp8_pack.cpp "${libs[@]}" -o tmp/vj_fp8_pack
else
 "${cxx[@]}" src/tests/test_pmc_staging.cpp -o tmp/test_staging
 "${cxx[@]}" src/tests/test_mtp_overlay.cpp tmp/upload.o "${libs[@]}" -o tmp/test_mtp_overlay
fi
