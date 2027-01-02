set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
bash wgate.sh wide9
if grep -E '5-wave|FAIL' wide9.gate;then exit 1;fi
nice -n19 g++ $F -DQ4_EMU wide9.cpp -o $O/checkwide9
nice -n19 $R/bin/hipcc $H wide9.cpp -o $O/wide9 -Wl,-rpath,$R/lib
for m in 9 16 17 30 32;do for fmt in 4 5; do nice -n19 $O/checkwide9 $m $fmt $((fmt%2)); done; done
for skew in 1 2;do nice -n19 $O/checkwide9 32 5 1 13 $skew;done
echo 'PASS 12 cases'
for m in 30 16; do for order in 0 1; do for fmt in 5 4; do
 log=wide$m.$order.$fmt
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/wide9 $m $fmt $order >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done; done; done
