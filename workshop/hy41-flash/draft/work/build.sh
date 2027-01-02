#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft
export ROCM_PATH=/srv/ai/toolchains/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
case $1 in
emu) ../../light.sh g++ -std=c++20 -O2 -DHY41_EMU -I. tests/test_hy41_draft_emu.cpp -o $b/emu; ../../light.sh $b/emu;;
addr) ../../light.sh g++ -std=c++20 -O2 -I. tests/test_hy41_draft.cpp -o $b/addr; ../../light.sh $b/addr;;
*probe) ../../light.sh g++ -std=c++20 -O2 -I. -D__HIP_PLATFORM_AMD__ -I$ROCM_PATH/include tools/hy41_draft_$1.cpp -L$ROCM_PATH/lib -Wl,-rpath,$ROCM_PATH/lib -lamdhip64 -o $b/$1;;
*) src=ops/kernels/vj_hy41_draft_$1.hip
../../light.sh hipcc -std=c++20 -O3 -I. -parallel-jobs=1 --offload-arch=gfx906 --genco $src -o $b/$1.hsaco
bash ../work/gate.sh "$1";;
esac
