#!/bin/bash
# Merged build pre33 and its CPU checks, memory limit 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash buildstg.sh 33 > scr/build33.log 2>&1; tail -2 scr/build33.log
sed 's#../src#stg#g; s#test_bounds #test_bounds33 #; s#\./test_bounds#./test_bounds33#' bounds.sh > bounds33.sh; $L bash bounds33.sh pre33 > scr/ends-bounds33.log 2>&1; tail -2 scr/ends-bounds33.log
a=0; d=0; for f in pre25/mod/vj_ds41_tile*.hsaco; do if cmp -s $f pre33/mod/$(basename $f); then a=$((a+1)); else d=$((d+1)); echo differs $f; fi; done; echo "tile modules same $a differ $d"
for k in gu_q1_0_mix gu_iq1s_mix gu_iq2xs_mix q5k_3072_cut q5k_2048_cut bf16_5120_k8; do cmp pre29/mod/vj_ds41_tile_$k.hsaco pre33/mod/vj_ds41_tile_$k.hsaco && echo same $k; done
