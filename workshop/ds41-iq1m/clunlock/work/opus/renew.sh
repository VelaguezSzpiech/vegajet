#!/bin/bash
# renew.sh: proof logs with the newest published simulator (real layers, old and new kernels, rebuilt probe card4)
cd "$(dirname "$0")"; eval "$(sed -n '3,5p' final.sh)"
{ python3 -c "import sys; sys.path.insert(0,'$IG'); import card; print('simulator',card.version())"; (cd card4mod; sha256sum *.hsaco)
for l in 7 4; do NODOWN=1 R r_gu_$l $l; done; for l in 4 11 10; do NOGU=1 R r_dn_$l $l; done
for l in 10 11 26 38 20; do NODOWN=1 R r_gu_$l $l; done; echo DONE; } > renew.log 2>&1
