set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -Ivariants -I../src'
# pre.gate is the sweep gate saved before pruning the losing kernels.
grep pack8 pre.gate
if grep -q '5-wave' pre.gate;then exit 1;fi
nice -n19 g++ $F -DQ4_EMU pre.cpp -o $O/checkpre
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip pre.cpp -o $O/pre -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 5 6; do nice -n19 $O/checkpre $m $fmt $((fmt==5?160:192)); done; done
echo 'PASS 10 cases'
for m in 30 16; do for fmt in 6 5; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/pre $m $fmt 192 >pre$m.$fmt 2>&1; done; done
