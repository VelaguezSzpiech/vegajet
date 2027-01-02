#!/bin/bash
# both runtimes one after the other on the same card; the second also runs when the first finds different bits
cd /srv/dev/projects/ds41-iq1m/clmega/work/ovl; A=(../mod/m10 w.hsaco ../rgu/rgu.hsaco ../../../clkern/work/pair/in.bin); r=0
for p in ovl_hsa ovl_kfd2; do taskset -c 9-11,21-23 timeout -k 5 50 ./$p "${A[@]}" || r=1; done; exit $r
