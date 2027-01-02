cd /srv/dev/projects/hy41-flash/split/work; for f in x64-[gwrs]4-*.log; do grep -H "BITS.*[1-9][0-9]* of [0-9]* r\|FAIL\|^vj_hy41" $f | awk '{print $1,$2,$3,$4,$5,$6,$7,$8}'; done; cat arms9-*.log
