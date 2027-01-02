# go.sh LOG CMD...  background simulation, waits up to 100 s
L=/srv/dev-bulk/builds/hy41/ffn/trips2/$1; shift; (cd /srv/dev-bulk/builds/hy41/ffn/trips2; setsid /srv/dev/projects/hy41-flash/sim.sh timeout 1800 "$@" > $L 2>&1; echo END >> $L) > /dev/null 2>&1 &
for i in $(seq 50); do sleep 2; tail -1 $L 2>/dev/null | /usr/bin/grep -q END && break; done; cut -c1-300 $L
