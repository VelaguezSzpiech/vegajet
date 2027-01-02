set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; sim=/srv/dev/projects/irongate/sim
D=${1:-plans11}
for m in 30 16; do
 while read rows l i count t u peak; do
  log=$D/replay.$m.$l.$i
  nice -n19 python3 -B $sim/record.py --out $log.jsonl --summary $log.json -- $O/replay11 $m $l $D/plan$m.$l.$i >$log.log 2>&1
  if grep -q 'TIME INVALID' $log.log;then echo "TIME INVALID $log";exit 1;fi
  echo "$log $(grep 'BIT EXACT' $log.log)"
 done <$D/cases$m.txt
done
