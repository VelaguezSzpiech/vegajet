#!/bin/bash
# r.sh THREADS KS NAME...   simulate one after the other
cd /srv/dev/projects/hy41-flash/split/work/gu; t=$1 k=$2; shift 2; for n in "$@"; do ABI=0x47525431 timeout 900 python3 -B gu.py /srv/dev-bulk/builds/hy41/split9/gu/$n.hsaco vj_hy41_gu_rt_23 $k -120 $t; done
