#!/bin/bash
cd /srv/dev/projects/hy41-flash/split/work/rows; export SIMT=1
timeout 900 python3 -B pairocc.py
for l in 20 13; do o=q8s_one_l16; [ $l = 13 ] && o=q8s_one_l8; d=down_row1_iq4xs; [ $l = 13 ] && d=down_row1_iq3s
for p in "lin_in4 lin_qk" "lin_qk lin_beside" "lin_beside q8s_val" "q8s_val $o" "$d q8_row1_nb8"; do timeout 600 python3 -B pairs.py $l $p 2>&1 | tail -4; done; done; echo done
