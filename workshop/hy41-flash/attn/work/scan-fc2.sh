#!/bin/bash
# scan-fc2.sh: forecasts of the scan with signed, finer bins (new kernel only: ONLY=1), and of the handed-over one for the negative cases
cd /srv/dev/projects/hy41-flash/attn/work; O=/srv/dev-bulk/builds/hy41/attn
r() { m=$1; n=$2; shift 2; env SIM_MEET=1 SIM_WORKERS=4 REPEAT=0 CARDS=1 ONLY=1 SUMMARY=$PWD/scan-$n.json "$@" timeout 500 $O/lin/sim5/forecast $O/hy41_scan_probe $m > scan-fc-$n.log 2>&1; echo "== $n rc=$? $*"; grep "last choice\|vj_hy41\|MEET\|rror\|FAIL\|wrong" scan-fc-$n.log | cut -c1-140; }
N=$O/vj_hy41_stripe_index.hsaco; H=$O/handover/vj_hy41_stripe_index.hsaco
r $N n200 OWN=50000 SPREAD=70
r $N n1m45 OWN=262143 SPREAD=45
r $N nneg200 OWN=50000 SPREAD=70 NEG=16
r $H hneg200 OWN=50000 SPREAD=70 NEG=16
r $N nneg1m OWN=262143 SPREAD=70 NEG=16
r $H hneg1m OWN=262143 SPREAD=70 NEG=16
r $N n1m78 OWN=262143 SPREAD=30
