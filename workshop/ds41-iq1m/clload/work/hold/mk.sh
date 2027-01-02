# builds probe + its single kernel into work/hold
set -e; cd /srv/dev/projects/ds41-iq1m/clload/src; W=$PWD/../work; export TMPDIR=$W/tmp; C=/opt/rocm-6.4.1; O=$W/hold
nice cmake -S . -B $W/gbuild -DVEGAJET_CPU_ONLY=ON >$W/gate.log 2>&1; nice cmake --build $W/gbuild -j2 --target vj_hsaco_gate >>$W/gate.log 2>&1
mkdir -p $O/mod; K=vj_bench_vram_read
$C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I. -Iinclude -o $O/$K.b ops/kernels/$K.hip
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$K.b --output=$O/mod/$K.hsaco --unbundle
$W/gbuild/vj_hsaco_gate $O/mod/$K.hsaco | tail -3
echo "$(sha256sum <$O/mod/$K.hsaco | cut -d' ' -f1) $(stat -c %s $O/mod/$K.hsaco) $K.hsaco" > $O/mod/SHA256SUMS
bash $W/build.sh H1 >/dev/null
nice g++ -std=c++17 -O2 -Wall -Wextra -I$W/gbuild/generated -I. -Iinclude -I/usr/include/libdrm -c tools/vj_holder_probe.cpp -o $O/probe.o
g++ -o $O/probe $O/probe.o $(ls $W/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl; ls -la $O/probe
