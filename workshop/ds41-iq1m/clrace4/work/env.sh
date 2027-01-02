W=/srv/dev/projects/ds41-iq1m/clrace4/work; S=/srv/dev/projects/ds41-iq1m/clrace4/src; CP=/srv/dev/projects/ds41-iq1m/clprefill/work
export TMPDIR=$W/tmp
. $CP/env.sh
lim() { systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 "$@"; }
