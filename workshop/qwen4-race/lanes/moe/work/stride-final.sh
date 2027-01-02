set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
nice -n19 ../../kbuild.sh moe vj_q4_moe_l >stride-final.gate
grep stride stride-final.gate
nice -n19 g++ $F -DQ4_EMU stride-final.cpp -o $O/checkfinal
nice -n19 $R/bin/hipcc $H stride-final.cpp -o $O/stride-final -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 4 5; do nice -n19 $O/checkfinal $m 13 $((fmt==4?192:160)) $fmt $((m*2)); done; done
for skew in 1 2;do nice -n19 $O/checkfinal 32 13 192 4 64 $skew;done
echo 'PASS 12 cases'
nice -n19 ../../hbuild.sh moe hoststride
echo 'HOST-PASS'
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
for ratio in ${RATIOS:-3}; do for m in 30 16; do for fmt in 4 5; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/stride-final $m 13 192 $fmt $((m*ratio)) >final$ratio.$m.$fmt 2>&1; done; done; done
