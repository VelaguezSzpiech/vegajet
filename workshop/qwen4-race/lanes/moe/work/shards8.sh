set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -I../src -Wno-unused-value -x hip stride-final.cpp -o $O/shards8 -Wl,-rpath,$R/lib
for m in 30 16; do for fmt in 4 5; do for ff in 160 192;do
 log=shard$m.$fmt.$ff
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/shards8 $m 13 $ff $fmt $((m*2)) >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done; done; done
