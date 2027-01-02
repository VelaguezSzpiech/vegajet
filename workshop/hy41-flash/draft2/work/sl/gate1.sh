cd /srv/dev-bulk/builds/hy41/draft2/w4; L=/srv/dev/projects/hy41-flash/draft2/work/sl/gate1.log
/srv/dev/projects/hy41-flash/sim.sh timeout 1500 python3 -B tools/hy41_trips_sim.py ../trips/dump.txt ../eng13/mod ../sl/mod/vj_hy41_engram_gate1.hsaco 6 > $L 2>&1; echo rc=$? >> $L; cat $L
