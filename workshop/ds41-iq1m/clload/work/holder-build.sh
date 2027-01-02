#!/bin/bash
# holder-build.sh NEW_BUILD MODULES — keep binaries used by outstanding jobs immutable.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$W/../src; export TMPDIR=$W/tmp
[[ $# == 2 && $1 =~ ^[[:alnum:]_-]+$ && -d $2 ]] || exit 2
B=$W/b/$1
mkdir "$B"
bash "$W/build.sh" "$1" "$(realpath "$2")"
mkdir "$B/holder" "$B/obj"; cp -p "$W/obj/hsaco_gate.o" "$B/obj/"  # preflight.py reads the kernel table from here
cp -r "$W/hold/mod" "$B/holder/mod"
"$W/gbuild/vj_hsaco_gate" "$B/holder/mod/vj_bench_vram_read.hsaco"
objects=()
for obj in "$W"/obj/*.o; do [[ $obj == */iq_prefill_decode.o ]] || objects+=("$obj"); done
nice -n 15 g++ -std=c++17 -O2 -I"$W/gbuild/generated" -I"$S" -I"$S/include" -I/usr/include/libdrm \
    "$S/tools/vj_holder.cpp" "${objects[@]}" -fopenmp -lpthread -ldl -o "$B/holder/vj_holder"
sha256sum "$B/holder/vj_holder" "$B/iq"
