export VJ_ALLOW_GPU=1 SIM_WORKERS=2; cd /srv/dev/projects/ds41-iq1m/main/work/t65
S="/srv/dev-bulk/irongate/scripts/run.sh python3 -B /srv/dev/projects/irongate/sim/record.py"
$S --summary /srv/dev-bulk/irongate/c1/b2.json -- b/q1_table_probe s_b2 kb2 > /srv/dev-bulk/irongate/c1/b2.log 2>&1 &
$S --summary /srv/dev-bulk/irongate/c1/old.json -- b/q1_table_probe /srv/dev/projects/ds41-iq1m/iq1s/work/hs kq > /srv/dev-bulk/irongate/c1/old.log 2>&1 &
wait; echo done > /srv/dev-bulk/irongate/c1/done
