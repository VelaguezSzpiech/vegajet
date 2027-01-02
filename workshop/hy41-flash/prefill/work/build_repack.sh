#!/bin/bash
# build_repack.sh   CPU proof (test_hy41_repack), kernel module and one-card probe of the repacking; no card
set -euo pipefail; W=$(cd "$(dirname "$0")" && pwd); S=$(realpath $W/../src-draft); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/repack; mkdir -p $O/mod $O/obj; cd $S
$R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 1; I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do [ $O/obj/$f.o -nt $S/core/$f.cpp ] && [ $O/obj/$f.o -nt $S/ops/kernels/hsaco_gates.txt ] || $R/heavy.sh g++ -std=c++20 -O2 -w $I -c $S/core/$f.cpp -o $O/obj/$f.o; done
$R/heavy.sh g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -Wall -Wextra -Wno-misleading-indentation $I tests/test_hy41_repack.cpp $O/obj/gguf_reader.o -o $O/test_repack -lpthread
$R/heavy.sh $O/test_repack /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf > $O/test.log 2>&1 || { tail -5 $O/test.log; exit 5; }; tail -1 $O/test.log
$R/heavy.sh python3 -B $W/modcheck_repack.py build $S $O/mod $O/modcache | tail -1; (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf --notes $O/mod/vj_hy41_repack.hsaco | grep -E '^ +\.(name: +vj|vgpr_count|private_segment_fixed_size)' | awk '{print $2}' | paste - - - 
$R/heavy.sh g++ -std=c++20 -O2 -Wall -Wextra -Wno-misleading-indentation $I tools/hy41_repack_probe.cpp $O/obj/*.o -lpthread -ldl -o $O/repack_probe; :; echo "DONE"
