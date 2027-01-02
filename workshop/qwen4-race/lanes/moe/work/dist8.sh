set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -I../src -Wno-unused-value -x hip dist8.cpp -o $O/dist8 -Wl,-rpath,$R/lib
nice -n19 python3 dist8.py --cases >dist8.cases
while read m f ff l; do
 log=dist$m.$l
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/dist8 $m $f $ff $l >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done <dist8.cases
