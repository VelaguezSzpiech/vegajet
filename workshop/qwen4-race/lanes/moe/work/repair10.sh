set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; sim=/srv/dev/projects/irongate/sim
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null;do sleep 2;done;fi
for arm in native pressure;do
 unset SIM_PAR
 if [ "$arm" = pressure ];then export SIM_PAR='{"l2_bytes":65536}';fi
 tag=$arm.bundle.30.192
 if grep -q 'FF192 F13' $tag.log;then
  for ext in json jsonl log; do mv "$tag.$ext" "excluded-$tag.$ext";done
  nice -n19 python3 -B $sim/record.py --out $tag.jsonl --summary $tag.json -- $O/bundle 30 4 192 13 >$tag.log 2>&1
 fi
 if grep -q 'TIME INVALID' $tag.log;then echo "TIME INVALID $tag";exit 1;fi
done
