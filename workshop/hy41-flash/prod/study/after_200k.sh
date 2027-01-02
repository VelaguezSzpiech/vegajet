#!/bin/bash
# after the 200K test: stop the live server (by its id), then the per-part times at 64K, 256K and 1M positions
O=/srv/dev-bulk/builds/hy41/prod; p=$(cat $O/tmp/live.pid)
until grep -qE '^PASS|^FAIL|rror' $O/tmp/n200.out || ! kill -0 $p 2>/dev/null; do sleep 3; done
tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q './vegajet-hy41' && kill -INT $p; for i in $(seq 60); do kill -0 $p 2>/dev/null || break; sleep 1; done; echo "server stopped after $i s"
for i in $(seq 90); do [ "$(curl -s http://127.0.0.1:7799/api | python3 -I -c 'import json,sys;print(max(c["junction"] for c in json.load(sys.stdin)["cards"]))')" -le 50 ] && break; sleep 4; done
cd /srv/dev/projects/hy41-flash/prod/work; HY41_PRE_STAMP=last SEC=150 PROG=$O/hy41_all EXTRA="--profile --prompt-mod $O/pmod --prompt-way 26" ./run_np.sh at-a 1048576 q5 "Hy4.1: time of every part of a reading batch and of a step at 64K, 256K and 1M positions" sw-at-65024:$O/at65536.i32:160: sw-at-261632:$O/at262144.i32:160: sw-at-1047552:$O/at1048064.i32:160: > $O/tmp/at-a.out 2>&1; echo "run ended rc=$?"
