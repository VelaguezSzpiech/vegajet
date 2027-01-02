#!/bin/bash
# forecasts of attn's striped scan 3f5866130be1 against today's launch, published simulator; one after the other
cd /srv/dev/projects/hy41-flash/core/work/scanfc; P=/srv/dev-bulk/builds/hy41/attn/hy41_scan_probe; H=/srv/dev-bulk/builds/hy41/attn/handover/vj_hy41_stripe_index.hsaco
echo "simulator $(tail -1 /srv/dev/projects/irongate/sim/VERSIONS | cut -c1-12)" > out.txt
r() { n=$1; shift; env SIM_WORKERS=3 REPEAT=0 CARDS=1 SUMMARY=$PWD/$n.json "$@" timeout 700 /srv/dev/projects/irongate/sim/forecast $P $H > $n.log 2>&1; echo "== $n rc=$? $*"; grep "last choice\|vj_hy41\|rror\|FAIL\|wrong" $n.log | cut -c1-150; }
{ r a200 OWN=50000 SPREAD=70; r b1m OWN=262143 SPREAD=45; r c200neg OWN=50000 SPREAD=70 NEG=16; r d1mneg OWN=262143 SPREAD=70 NEG=16; } >> out.txt
