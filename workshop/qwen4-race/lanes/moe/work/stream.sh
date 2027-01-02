set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
nice -n19 ../../kbuild.sh moe vj_q4_moe_l >stream.gate
grep stream stream.gate
nice -n19 g++ $F -DQ4_EMU stream.cpp -o $O/checkstream
nice -n19 $R/bin/hipcc $H stream.cpp -o $O/stream -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 4 5; do nice -n19 $O/checkstream $m 13 $((fmt==4?160:192)) $fmt $((m*2)); done; done
for skew in 1 2;do nice -n19 $O/checkstream 32 13 192 5 64 $skew;done
echo 'PASS 12 cases'
nice -n19 ../../hbuild.sh moe hoststream
echo HOST-PASS
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
for m in 30 16; do for fmt in 4 5; do
 log=stream$m.$fmt
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/stream $m 13 192 $fmt $((m*2)) >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done; done
