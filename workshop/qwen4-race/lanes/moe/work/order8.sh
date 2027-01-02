set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
bash wgate.sh order8
if grep -E '5-wave|FAIL' order8.gate;then exit 1;fi
nice -n19 g++ $F -DQ4_EMU order8.cpp -o $O/checkorder
nice -n19 $R/bin/hipcc $H order8.cpp -o $O/order8 -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 4 5; do nice -n19 $O/checkorder $m $fmt $((fmt==4?160:192)); done; done
for skew in 1 2;do nice -n19 $O/checkorder 32 5 192 13 $skew;done
echo 'PASS 12 cases'
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
for m in 30 16; do for fmt in 5 4; do
 log=order$m.$fmt
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/order8 $m $fmt 192 >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done; done
