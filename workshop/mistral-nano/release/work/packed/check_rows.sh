set -eu
src=$(realpath ../../src)
export TMPDIR="$PWD"
for flag in -DM5N_PACKED -UM5N_PACKED; do
    /srv/dev/opt/therock-7.12/lib/llvm/bin/clang++ -std=c++20 -O2 -ffp-contract=off -I"$src/tests/m5n_fast_emu" -I"$src/tools/m5n" -I"$src" -I"$src/ops/kernels/m5n" "$flag" check_rows.cpp -o check_rows
    ./check_rows
done
