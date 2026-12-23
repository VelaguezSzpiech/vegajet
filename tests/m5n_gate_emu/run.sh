#!/bin/sh
# run.sh WORKDIR [BASE_COMMIT]: old and new kernel bodies on random input on the CPU, outputs compared byte for byte.
# Checks the source, not the compiled GPU code: the register pins (VJ_OPAQUE, VJ_AFTER, VJ_FIRST_LANE) are empty here.
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd); w=$1; base=${2:-9175ba9}
rm -rf "$w/old" "$w/new"; mkdir -p "$w/old" "$w/new"
git -C "$root" archive "$base" ops core tools/m5n/emu.hpp | tar -x -C "$w/old"
cp -r "$root/ops" "$root/core" "$w/new/"; mkdir -p "$w/new/tools/m5n"; cp "$root/tools/m5n/emu.hpp" "$w/new/tools/m5n/"
sed -i 's/extern __shared__ \(.*\) uint8_t lds\[\];/static \1 uint8_t lds[65536];/' "$w"/*/ops/kernels/vj_gemv_q8_body.hiph
cxx=${CXX:-${ROCM_PATH:-/opt/rocm}/lib/llvm/bin/clang++}
f="-std=c++17 -O2 -mfma -mf16c -ffp-contract=on -Wno-everything -fPIC -shared -fvisibility-inlines-hidden -Wl,-Bsymbolic -I$here"
for t in old new; do
    d=; [ $t = new ] && d=-DGATE_NEW
    $cxx $f $d -I"$w/$t" -I"$w/$t/tools/m5n" -I"$w/$t/ops/kernels" -I"$w/$t/ops/kernels/m5n" "$here/unit.cpp" -o "$w/$t.so"
done
$cxx -std=c++17 -O2 -Wno-everything -I"$here" -I"$w/new" -I"$w/new/tools/m5n" -I"$w/new/ops/kernels" -I"$w/new/ops/kernels/m5n" "$here/main.cpp" -ldl -o "$w/main"
for g in gdp fmv gemv moe; do "$w/main" "$w/old.so" "$w/new.so" $g & p="${p:-} $!"; done
r=0; for i in $p; do wait $i || r=1; done; exit $r
