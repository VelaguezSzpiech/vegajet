#!/bin/bash
# tl.sh   inside one sim.sh slot: timelines of one site, one row, card 1, waves 0 to 3, one simulator thread (repeatable)
W=/srv/dev-bulk/builds/hy41/draft2/w4; O=/srv/dev-bulk/builds/hy41/draft2/site; B=$W/../eng9/mod/site4_send64.hsaco
for m in site4_send64 site4_send64_duo site4_send64_mix; do M=$O/mod/$m.hsaco; [ $m = site4_send64 ] && M=$B; for w in 0 1 2; do
RTL=1 RTLF=$O/tl.$m.w$w SIM_TLW=$w SIMT=1 timeout 60 python3 -B $W/tools/hy41_site_mix_sim.py $B $M quick 2>&1 | grep -c PASS; done; done
