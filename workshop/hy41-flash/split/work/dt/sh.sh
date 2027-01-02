cd /srv/dev/projects/hy41-flash/split/work/dt
for r in sh0 sh1 sh2 sh3 sh4; do for f in 23 21 18; do echo "== $f $r"; ROUTE=$r F=$f timeout 900 python3 -B new.py m$f 12 2,3,4 2>&1 | grep "^k\|Err"; done; done; echo END
