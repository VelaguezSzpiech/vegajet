set -eu
export TMPDIR=$PWD/build HOME=$PWD/build UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=halt_on_error=1
cd source
test=test_hy41_$1
src=$test
flags=()
if [[ $# == 2 ]]; then
    src=test_hy41_moe_m12
    flags=(-DGF=$2 -DUF=$2 -DDF=$2 -fno-strict-aliasing)
fi
g++ -std=c++20 -O2 -ffp-contract=off -DHY41_EMU -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie -I. -I../build "${flags[@]}" tests/$src.cpp -o ../build/$test
../build/$test
