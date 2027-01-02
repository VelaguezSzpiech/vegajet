set -e
export TMPDIR=$PWD/tmp
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'
nice -n19 g++ $F -DQ4_EMU probe.cpp -o $O/check
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip probe.cpp -o $O/probe -Wl,-rpath,$R/lib
