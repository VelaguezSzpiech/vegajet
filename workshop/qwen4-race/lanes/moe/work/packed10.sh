set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
if [ "${RUN_BUILT:-0}" != 1 ];then
bash wgate.sh packed10
if grep -E '5-wave|FAIL' packed10.gate;then exit 1;fi
nice -n19 g++ $F -DQ4_EMU packed10.cpp -o $O/checkp10
nice -n19 $R/bin/hipcc $H packed10.cpp -o $O/p10 -Wl,-rpath,$R/lib
for m in 9 16 17 30 32;do for fmt in 5 6; do nice -n19 $O/checkp10 $m $fmt $((fmt==5?160:192)) $((fmt%2)); done; done
for skew in 1 2;do nice -n19 $O/checkp10 32 6 192 1 $skew;done
echo 'PASS 12 cases'
fi
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
for m in 30 16; do for order in 1 0; do for fmt in 6 5; do
 log=p10$m.$order.$fmt
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/p10 $m $fmt 192 $order >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done; done; done
