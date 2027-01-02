#!/bin/bash
set -eu
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 PATH=/srv/dev/opt/therock-7.12/llvm/bin:$PWD/../repo/build-gpu:$PATH
exec 8<../locks/compile_0.lock 9<../compile_0.lock
flock 8; flock 9
../fast_lab/compile_hsaco.sh "$PWD/$1.hip" "$PWD/$1.hsaco" --max-vgpr 40 > "$1.log" 2>&1 || { tail -30 "$1.log"; exit 1; }
llvm-objdump -d "$1.hsaco" > "$1.isa"
readelf -SW "$1.hsaco" | grep ' .text '
tail -20 "$1.log"
