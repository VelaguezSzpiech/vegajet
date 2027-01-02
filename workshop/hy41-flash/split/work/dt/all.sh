cd /srv/dev/projects/hy41-flash/split/work/dt
for r in "" mix same; do for f in 23 21 18; do echo "== $f $r"; ROUTE=$r F=$f timeout 900 python3 -B new.py m$f 12 2,3,4 | grep "^k"; done; done; echo END
