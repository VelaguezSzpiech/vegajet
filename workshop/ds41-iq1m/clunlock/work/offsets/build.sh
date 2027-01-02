#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
python3 offsets/gen.py
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I../src -I../src/include -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=1 offsets/down.hip -o offsets/down.b
/opt/rocm/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=offsets/down.b --output=offsets/down.hsaco --unbundle
llvm-objdump-18 -d --mcpu=gfx906 offsets/down.hsaco >offsets/down.isa
python3 ../src/tools/vj_strict_gate.py --max-vgpr 40 --src offsets/down.hip offsets/down.hsaco
