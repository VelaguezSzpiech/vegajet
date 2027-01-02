set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -Ivariants -I../src'
nice -n19 g++ $F -DQ4_EMU epi.cpp -o $O/checkepi
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip epi.cpp -o $O/epi -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 4 5; do nice -n19 $O/checkepi $m $fmt $((fmt==4?160:192)); done; done
echo 'PASS 10 cases'
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
for m in 30 16; do for fmt in 4 5; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/epi $m $fmt 192 >epi$m.$fmt 2>&1; done; done
