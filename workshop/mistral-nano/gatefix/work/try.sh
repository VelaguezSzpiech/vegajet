#!/bin/sh
# try.sh FILE KERNEL: build work tree version, gate, stats against base, pressure
cd /srv/dev-bulk/builds/m5n/gatefix/work
./cc.sh ../src vj_m5n_$1 x/$1 && ./g1f.sh x/$1.co && for k in $2; do ./stat.py base/vj_m5n_$1.s x/$1.s vj_m5n_$k; done
