set -eu
src=$(realpath ../../src)
export TMPDIR="$PWD"
sed -e 's/extern __shared__ uint4 xq\[\];/static uint4 xq[1600];/' -e '/asm volatile/d' "$src/ops/kernels/m5n/vj_m5n_once20.hip" >once20_emu.hpp
/srv/dev/opt/therock-7.12/lib/llvm/bin/clang++ -std=c++20 -O2 -ffp-contract=off -I"$src/tests/m5n_fast_emu" -I"$src/tools/m5n" -I"$src" -I"$src/ops/kernels/m5n" check_once20.cpp -o check_once20
./check_once20
