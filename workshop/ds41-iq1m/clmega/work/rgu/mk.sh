#!/bin/bash
# builds the prototype rgu.hsaco and its probe
set -e; cd "$(dirname "$0")"; S=../../src
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I $S -I $S/include -o rgu.bundle rgu.hip 2>err.txt
/opt/rocm-6.4.1/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=rgu.bundle --output=rgu.hsaco --unbundle
/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf --notes rgu.hsaco | grep -E "vgpr_count|spill|group_segment_f"
g++ -std=c++17 -O2 -fopenmp -D__HIP_PLATFORM_AMD__ -I$S -I$S/include -I$S/tools -I../gbuild/generated -I/opt/rocm-6.4.1/include probe.cpp $(ls ../obj/*.o | grep -v 'iq_prefill_decode\|kfd_runtime\|kfd_backend') -Wl,--gc-sections -L/opt/rocm-6.4.1/lib -Wl,-rpath,/opt/rocm-6.4.1/lib -lamdhip64 -lpthread -ldl -no-pie -o probe
