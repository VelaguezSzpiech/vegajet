export LS_PAR='{"dram": 560.0, "fetch": 175}'; F="-DVJ_HY_FLAT -DVJ_HY_VGPR=48"
echo "== old"; bash /srv/dev/projects/hy41-flash/ffn/work/cold/crit.sh z0; echo "== t2last"; bash /srv/dev/projects/hy41-flash/ffn/work/cold/crit.sh z1 $F; for r in 2 3 4; do echo "== ring $r"; bash /srv/dev/projects/hy41-flash/ffn/work/cold/crit.sh zr$r $F -DVJ_HY_RING=${r}u; done
