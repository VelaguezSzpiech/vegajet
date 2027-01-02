#!/bin/bash
# scan-addr.sh: addresses of the striped scan, in the simulator that stops at the first access outside live memory
cd /srv/dev/projects/hy41-flash/attn/work
r() { n=$1; shift; timeout 400 taskset -c 0-5 ./scan.sh sim $n "$@" > scan-addr-$n.log 2>&1; echo "== $* rc=$?"; grep "wrong\|outside\|rror\|FAIL\|PASS\|equal" scan-addr-$n.log | cut -c1-140; }
r x1 OWN=262143 SPREAD=60 CARDS=1
r x2 OWN=262144 WHOLE=1 SPREAD=60
r x3 OWN=250000 SPREAD=60 CARDS=1
r x4 OWN=50000 SPREAD=60 CARDS=3
r x5 OWN=1212 CARDS=3
r x6 OWN=262143 SPREAD=70 CARDS=1 NEG=16 ONLY=1
r x7 OWN=50000 SPREAD=70 CARDS=3 NEG=13
