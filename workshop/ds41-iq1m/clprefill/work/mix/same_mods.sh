#!/bin/bash
# Every old tile module, compiled from the changed sources, against pre25
cd /srv/dev/projects/ds41-iq1m/clprefill/work
OUT=$PWD/tmp/same29 python3 -I addmod.py pre29 $(ls pre25/mod | grep vj_ds41_tile | sed 's/.hsaco//')
a=0; d=0; for f in tmp/same29/*.hsaco; do if cmp -s $f pre25/mod/$(basename $f); then a=$((a+1)); else d=$((d+1)); echo differs $f; fi; done; echo "same $a differ $d of $(ls pre25/mod | grep -c vj_ds41_tile)"
