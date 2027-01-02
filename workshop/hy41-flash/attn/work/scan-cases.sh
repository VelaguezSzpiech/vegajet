#!/bin/bash
# scan-cases.sh: every CPU case of the striped scan, final sources; each case has a time limit, six CPUs at most small: through ../../light.sh, whole (after small): through ../../heavy.sh
set -u; cd /srv/dev/projects/hy41-flash/attn/work; O=/srv/dev-bulk/builds/hy41/attn; bad=0
sha256sum ../src-scan/ops/kernels/vj_hy41_stripe_scan.hiph ../src-scan/ops/kernels/vj_hy41_index.hip ../src-scan/tools/hy41_scan_probe.cpp
r() { echo "== $*"; env "$@" timeout ${LIMIT:-240} taskset -c 0-5 nice -n 19 stdbuf -oL $O/emu_scan kernels; local c=$?; [ $c = 0 ] || { bad=1; echo "CASE FAILED rc=$c: $*"; }; }
P=${1:-small}; if [ $P = small ]; then
EMU_CLOCK=1 LIMIT=60 ./scan.sh cpu FAIL=1 OWN=50000 CARDS=1 || { echo "CASE FAILED: missing group"; exit 1; }
for o in 512 1212 50000 250000 262143; do r OWN=$o SPREAD=60; done
for k in 0 3 4 5 6 7; do r KEYS=$k OWN=1212; r KEYS=$k OWN=50000 CARDS=1; done
for n in 0 3 13 16; do r NEG=$n OWN=1212; r NEG=$n OWN=50000 CARDS=1; r NEG=$n KEYS=3 OWN=1212 CARDS=1; r NEG=$n KEYS=4 OWN=1212 CARDS=1; r NEG=$n KEYS=5 OWN=1212 CARDS=1; r NEG=$n OWN=262143 CARDS=1 SPREAD=100; done
else for k in 2 3 7; do r WHOLE=1 CARDS=1 OWN=262144 KEYS=$k; done; fi
[ $bad = 0 ] && echo "ALL CASES PASS ($P)" || echo "SOME CASES FAILED"
