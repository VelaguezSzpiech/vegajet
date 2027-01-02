set -e
export TMPDIR=$PWD/tmp
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'
# capture11.patch is diagnostic only and is not required for replay.
if grep -q 'struct MoeTrace11' ../src/tools/q4/q4_moe.hpp;then
 nice -n19 g++ -Imock $F tap11.cpp -o $O/tap11
 nice -n19 $O/tap11 >tap11.log
 tail -1 tap11.log
fi
nice -n19 python3 -B tap11.py tap11.log tmp/mockplans >mock11.log
nice -n19 g++ $F -DQ4_EMU replay11.cpp -o $O/checkreplay11
nice -n19 $O/checkreplay11 16 0 tmp/mockplans/plan16.0.0
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip replay11.cpp -o $O/replay11 -Wl,-rpath,$R/lib
echo HOST-PASS
