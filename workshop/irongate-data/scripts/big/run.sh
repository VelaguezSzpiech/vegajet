cd /srv/dev/projects/ds41-iq1m/clprefill/work; export REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4; O=/srv/dev-bulk/irongate/scripts/big
for j in q1_0:2:-mid q1_0:1:-big iq1s:1:-big; do IFS=: read f w T <<< $j
 WAVES=$w ONLY=$f MEM=4G /srv/dev-bulk/irongate/scripts/run.sh /usr/bin/time -f "peak %M KB %e s" python3 /srv/dev-bulk/irongate/cand/record.py --summary $O/$f$T.json -- mix/mix3 pre29/mod > $O/$f$T.log 2>&1; done; echo done > $O/done
