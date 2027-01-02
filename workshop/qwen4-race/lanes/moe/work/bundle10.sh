set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
nice -n19 ../../kbuild.sh moe vj_q4_moe_l >bundle10.gate
if grep -E '5-wave|FAIL' bundle10.gate;then exit 1;fi
nice -n19 g++ $F -DQ4_EMU bundle10.cpp -o $O/checkbundle
nice -n19 $R/bin/hipcc $H bundle10.cpp -o $O/bundle -Wl,-rpath,$R/lib
for m in 9 16 17 30 32;do for fmt in 4 5; do nice -n19 $O/checkbundle $m $fmt $((fmt==4?160:192)); done; done
for skew in 1 2;do nice -n19 $O/checkbundle 32 4 192 13 $skew;done
echo 'PASS 12 cases x 8 switch settings'
nice -n19 ../../hbuild.sh moe hostbundle
echo 'HOST-PASS'
for m in 30 16; do for fmt in 5 4; do
 log=bundle$m.$fmt
 SUMMARY=$PWD/$log.json nice -n19 /srv/dev/projects/irongate/sim/forecast $O/bundle $m $fmt 192 >$log 2>&1
 if grep -q 'TIME INVALID' $log;then echo "TIME INVALID $log";exit 1;fi
done; done
