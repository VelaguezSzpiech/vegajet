#!/bin/bash
# build9.sh engine|tests   split9: source with down64 and gux64. Modules: those of split8 plus the eight new ones of x64-g4 and x64-w4. engine through ../../heavy.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; B=/srv/dev-bulk/builds/hy41; O=$B/split9; mkdir -p $O/obj $O/mod $O/t $O/cmake; export TMPDIR=$O OUT=$O
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
case $1 in
engine) bash tools/hy41_build.sh gates
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $G -O2 -c core/$f.cpp -o $O/obj/$f.o; done
  $G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o; g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl; echo engine, slide $(grep -c VJ_VA_SLIDE $O/hy41_engine);;
mods) rm -f $O/mod/*.hsaco; cp $B/split8/mod/*.hsaco $O/mod/; cp $B/split8/x64-g4/mod/vj_hy41_gu_x64_*.hsaco $B/split8/x64-w4/mod/vj_hy41_down_x64_*.hsaco $O/mod/
  (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); echo modules $(ls $O/mod/*.hsaco | wc -l);;
tests) for t in lists:real_arms waits:split_wait; do g++ -std=c++20 -O2 -w -I. tests/test_hy41_${t#*:}.cpp core/gguf_reader.cpp -o $O/test_${t%%:*}; done
  g++ -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $O/arm_list; echo tests built;;
esac
