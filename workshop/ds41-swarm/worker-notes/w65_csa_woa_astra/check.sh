#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" MAKEFLAGS=-j2
k=vj_ds41_csa_woa_split
nice -n 15 bash ../bin/flock_wrap.sh python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/fast_compile_gate.py --json --max-vgpr 40 "$k.hip" "$k.hsaco" > gate.json
python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 16384 --kernarg-map split.kernargs --src "$k.hip" "$k.hsaco"
python3 verify.py
nice -n 15 g++ -std=c++20 -O3 -ffp-contract=off -I../repo -I../repo/include -I../repo/ops/kernels oracle.cpp -o oracle
nice -n 15 ./oracle
git -C ../repo apply --check "$PWD/vm_engine.cpp.diff" "$PWD/registration.diff"
git -C ../repo apply --numstat "$PWD/vm_engine.cpp.diff" "$PWD/registration.diff"
