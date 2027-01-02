set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
nice -n19 $R/bin/hipcc $H tile.cpp -o $O/tile4 -Wl,-rpath,$R/lib
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
sim=/srv/dev/projects/irongate/sim
for kind in tile4 stride-final once; do
 for m in 30 16; do for fmt in 4 5; do
  case $kind in tile4) tag=newtile; args=();; stride-final) tag=final2.; args=($((m*2)));; once) tag=newonce; args=();; esac
  log=$tag$m.$fmt
  echo "$log $(tail -1 $sim/VERSIONS)"
  SUMMARY=$PWD/$log.json nice -n19 $sim/forecast $O/$kind $m 13 192 $fmt "${args[@]}" >$log 2>&1
  if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
 done; done
done
