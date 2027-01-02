# Full diagnostics from the published simulator used by forecast; no replay or private clock.
set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; sim=/srv/dev/projects/irongate/sim
for arm in native pressure; do
 unset SIM_PAR
 if [ "$arm" = pressure ];then export SIM_PAR='{"l2_bytes":65536}';fi
 for spec in 'pair 30 4 192 13' 'bundle 30 4 192 13' 'pair 30 4 160 13' 'pair 16 4 192 13';do
  set -- $spec; name=$1;shift;tag=$arm.$name.$1.$3
  nice -n19 python3 -B $sim/record.py --out $tag.jsonl --summary $tag.json -- $O/$name "$@" >$tag.log 2>&1
  if grep -q 'TIME INVALID' $tag.log;then echo "TIME INVALID $tag";exit 1;fi
 done
done
