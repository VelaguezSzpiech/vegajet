set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
bash wgate.sh once
grep -E 'all_|plan_all' once.gate
nice -n19 g++ $F -DQ4_EMU once.cpp -o $O/checkonce
nice -n19 $R/bin/hipcc $H once.cpp -o $O/once -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 4 5; do nice -n19 $O/checkonce $m 13 $((fmt==4?192:160)) $fmt; done; done
for skew in 1 2;do nice -n19 $O/checkonce 32 13 192 5 $skew;done
echo 'PASS 12 cases'
if [ -n "$1" ];then while kill -0 "$1" 2>/dev/null; do sleep 2;done; fi
for m in 30 16; do for fmt in 4 5; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/once $m 13 192 $fmt >once$m.$fmt 2>&1; done; done
