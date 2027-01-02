#!/bin/bash
# build_probe.sh   hy41_prefill_sums_probe on the device core of split9/wk (as heads64a: it has check_local_probe) and the gate list of plain/diag2, with modules and data in plain/sums1; the hash list is written last
set -euo pipefail; B=/srv/dev-bulk/builds/hy41/plain; S=$B/diag2; O=$B/sums1; R=/srv/dev/projects/hy41-flash; E=$B/engine_same1/mod; mkdir -p $O/mod $O/obj; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1; rm -f $O/SHA256SUMS; C=/srv/dev-bulk/builds/hy41/split9/wk; cd $C
cp -f $E/vj_hy41_prefill_gemm.hsaco $E/vj_hy41_prefill_dense.hsaco $B/diag2-out/mod/vj_hy41_prefill_diag2.hsaco $O/mod/; cp -f /srv/dev-bulk/builds/hy41/split9/h64/mod/{c3,vj_kfd_base}.hsaco $O/mod/
[ -e $O/sums.bin ] || $R/light.sh timeout 300 python3 $R/plain/work/diag2/prep_sums.py $O/sums.bin
$R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
grep '"vj_c_' $B/../split9/h64/cmake/generated/hsaco_gates.inc >> $O/cmake/generated/hsaco_gates.inc      # filler module of the probes, not in the engine's list
F="-std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"; L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"
rm -f $O/obj/*.o; for f in $L; do [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh timeout 100 g++ $F -w -c core/$f.cpp -o $O/obj/$f.o; done
$R/light.sh timeout 100 g++ $F -Wall -Wno-misleading-indentation $S/tools/hy41_prefill_sums_probe.cpp $(for f in $L; do echo $O/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/sums_probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
cd $O; sha256sum sums_probe sums.bin mod/*.hsaco mod/SHA256SUMS > SHA256SUMS; echo built; ls -la sums.bin
