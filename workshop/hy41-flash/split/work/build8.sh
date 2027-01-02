#!/bin/bash
# build8.sh   Merged source (base of 10:34 + split_q + UploadGuard) in split8. Modules: those of the base bundle plus the four card-proven ones of split7. Through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split8; mkdir -p $O/obj $O/mod $O/t $O/cmake; export TMPDIR=$O OUT=$O
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
bash tools/hy41_build.sh gates
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $G -O2 -c core/$f.cpp -o $O/obj/$f.o; done
rm -f $O/mod/*.hsaco; cp /srv/dev-bulk/builds/hy41/attn/lin/bundle/mod/*.hsaco $O/mod/; rm -f $O/mod/vj_hy41_split_{in,norm}{,_log}.hsaco; cp /srv/dev-bulk/builds/hy41/split7/mod/vj_hy41_split_{in2,norm2}{,_log}.hsaco $O/mod/
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); echo modules $(ls $O/mod/*.hsaco | wc -l)
$G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o; g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl; echo engine
