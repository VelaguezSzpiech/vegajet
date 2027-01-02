#!/bin/bash
# build7.sh   Objects, probe and engine of the present source in split7, modules: those of split6 (unchanged kernels) + the new ones. Through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split7 L=/srv/dev-bulk/builds/hy41/line; mkdir -p $O/obj $O/mod; export TMPDIR=$O OUT=$O
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
bash tools/hy41_build.sh gates
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $G -O2 -c core/$f.cpp -o $O/obj/$f.o; done
for p in split_probe site_line_probe; do $G -O1 tools/hy41_$p.cpp $(ls $O/obj/*.o | grep -v hy41_engine) -o $O/$p -lpthread -ldl; done; echo probe; [ "$1" != probe ] || exit 0
cp /srv/dev-bulk/builds/hy41/split6/mod/*.hsaco $O/mod/; rm -f $O/mod/vj_hy41_split_{in,norm}{,_log}.hsaco; cp $L/mod/vj_hy41_split_{in2,norm2}{,_log}.hsaco $L/mod/site4_line{,_log}.hsaco $O/mod/
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); echo modules $(ls $O/mod/*.hsaco | wc -l)
$G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o; g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl; echo engine
