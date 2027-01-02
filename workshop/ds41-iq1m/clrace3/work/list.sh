#!/bin/bash
# list.sh POS ROWS SWITCHES OUT : launch list of a real step + order_check + lost_check (after list_build.sh)
W=/srv/dev/projects/ds41-iq1m/clrace3/work; d=$W/tmp/lo/$4.tsv; rm -f $d
VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 taskset -c 0-8,12-20 nice timeout 110 $W/tmp/lo/list ${MOD:-$W/mod/m17u} $d $1 $2 $3 2>$d.err | tail -1
grep RECORDER $d.err; [ -s $d ] || exit 1
python3 -I $W/../../gate/order_check.py $d | cut -c1-240 | tail -${N:-3}; python3 -I $W/../../clctx/src/tests/lost_check.py $d | cut -c1-240 | tail -${N:-3}
