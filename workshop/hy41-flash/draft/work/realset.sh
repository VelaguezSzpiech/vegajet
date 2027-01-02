#!/bin/bash
# realset.sh   the whole draft step with real weights, all arms that decide about s4 and about 2 to 4 rows
cd /srv/dev/projects/hy41-flash/draft/work
D=/srv/dev-bulk/builds/hy41/draft/dumps; mkdir -p $D
r() { ./realstep.sh run "$@"; echo "$3 rc=$? $(tail -n 1 realstep/$3.log)"; }
( r short best6+tail3+s4 s4_short --steps 2 --dump $D/real_s4_short.bin
r short best6+s4+r3 s4r3_short --steps 2
r long best6+tail3+s4 s4_long --steps 2 --dump $D/real_s4_long.bin
r long best6+s4+r3 s4r3_long --steps 1 ) &
A=normf+normv+lines+hshare+pickpar+headp
r long best6+tail3 base_long --steps 1 --dump $D/real_base_long.bin
r long best6+r3 r3_long --steps 1 --dump $D/real_r3_long.bin
r short best6+s4+r3+$A all_short --steps 2 --dump $D/real_all_short.bin
r long best6+s4+r3+$A all_long --steps 2 --dump $D/real_all_long.bin
r short best6+r3+$A allnos4_short --steps 1
r short best6+r4 r4_short --steps 1; r short best6 seven_short --steps 1
r long best6+tail3+s4 s4_old_long --steps 1 --old-counters
wait; echo SETDONE
