set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe
for mode in dpp tail; do
 arg=0; if [ "$mode" = tail ]; then arg=-.09; fi
 for m in 30 16; do for fmt in 4 5; do
  nice -n19 /srv/dev/projects/irongate/sim/forecast $O/probe $m 13 192 $fmt $arg >$mode$m.$fmt 2>&1
 done; done
done
