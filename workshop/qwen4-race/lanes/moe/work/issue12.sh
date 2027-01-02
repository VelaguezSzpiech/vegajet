set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'
nice -n19 bash wgate.sh issue12
nice -n19 g++ $F -DQ4_EMU issue12.cpp -o $O/check12
nice -n19 $O/check12 16 0 tmp/mockplans/plan16.0.0
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip issue12.cpp -o $O/issue12 -Wl,-rpath,$R/lib
for arg in 30.8.10 30.29.33 16.1.24 16.24.6;do
 nice -n19 /srv/dev/projects/irongate/sim/forecast $O/issue12 $(echo $arg|cut -d. -f1,2|tr . " ") plans11/plan$arg >issue12.$arg.log 2>&1
 grep -E 'BIT EXACT|TIME INVALID|FAIL' issue12.$arg.log
done
