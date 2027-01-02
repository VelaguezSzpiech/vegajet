#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft
export ROCM_PATH=/srv/ai/toolchains/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
../../light.sh bash -ec '
 b=$1
 g++ -std=c++20 -O2 -DHY41_EMU -I. tests/test_hy41_draft_shared.cpp -o $b/checkshared
 $b/checkshared
 hipcc -std=c++20 -O3 -I. -parallel-jobs=1 --offload-arch=gfx906 --genco ops/kernels/vj_hy41_draft_shared.hip -o $b/shared.hsaco
 bash ../work/gate.sh shared
 g++ -std=c++20 -O2 -I. -D__HIP_PLATFORM_AMD__ -I$ROCM_PATH/include tools/hy41_draft_shared_probe.cpp -L$ROCM_PATH/lib -Wl,-rpath,$ROCM_PATH/lib -lamdhip64 -o $b/shared_probe
 echo READY
' _ "$b"
