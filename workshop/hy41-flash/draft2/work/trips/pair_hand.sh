# pair.sh SEEDS LOG [KERNEL...]
S=$1 L=$2; shift 2; cd /srv/dev-bulk/builds/hy41/draft2/w4
/srv/dev/projects/hy41-flash/sim.sh timeout 1500 python3 -B tools/hy41_trips_sim.py ../trips/dump.txt ../eng12/mod ../hand-trips/mod/vj_hy41_trips.hsaco $S "$@" > $L 2>&1; echo "rc=$?" >> $L; cat $L
