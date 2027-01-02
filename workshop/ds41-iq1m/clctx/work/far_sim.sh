#!/bin/bash
# far_sim.sh OUT "PIECE N ROWS RATIO" ... : each piece alone and pinned; a piece counts only with its PASS line and rc=0 (the simulator also waits while cards measure)
cd "$(dirname "$0")"; export TMPDIR=$PWD/tmp; o=$1; shift; { echo "source $(sha256sum far_probe.cpp | cut -c1-16) modules $(sha256sum mod/t1/SHA256SUMS | cut -c1-16)"; } > $o
for a in "$@"; do set -- $a; echo "== piece $1, $2 words, rows $3, ratio $4" >> $o; PIECE=$1 timeout 3000 taskset -c 0-8,12-20 nice /srv/dev/projects/irongate/sim/forecast tmp/far_probe $PWD/mod/t1 /srv/dev-bulk/vj-ds41-swarm/clctx-state/n20k.state $2 $3 $4 >> $o 2>&1; echo "rc=$?" >> $o; done
