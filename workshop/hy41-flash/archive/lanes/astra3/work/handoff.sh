#!/bin/bash
set -eu
cd ../src
D=/srv/dev-bulk/builds/hy41/astra3; E=${D%/*}/split9/engg
O=$D/ready-$1; mkdir -p $O/mod
for v in "$@"; do
 f=$(echo $D/$v/*.hsaco); n=$(basename "$f" .hsaco)
 d=${v:1}; if [[ $v == t* ]]; then d=8; cp $D/$v/tail.hip $O/$v.hip; fi
 g++ -O2 -std=c++20 -I. -DVJ_DR_DECODE=$d tools/hy41_climb_plan.cpp -o $O/check && $O/check || exit 1
 python3 -B tools/hy41_fp_check.py "$f:$n" "$E/mod/$n.hsaco:$n"
 $E/hsaco_gate "$f"
 python3 -B tools/hy41_hazard_check.py "$f"
 python3 -B tools/hy41_barrier_check.py "$f"
 cp "$f" $O/mod/
done
cp $E/pack-krow-sp.txt $O/
cd $O/mod
for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
