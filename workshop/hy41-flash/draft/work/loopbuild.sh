#!/bin/bash
# loopbuild.sh gates engine: engine with the draft model, build folder loop
cd /srv/dev/projects/hy41-flash/draft/src; T=/srv/dev-bulk/builds/hy41/draft/loop; export TMPDIR=$T; P="--param ggc-min-expand=5 --param ggc-min-heapsize=16384"
I="-I. -I$T/cmake/generated -Iinclude -I/usr/include/libdrm"
b() { o=$1; shift; rm -f $o; "$@" -o $o 2>&1 | grep -E "error|Killed|undefined" | head -20; [ -s $o ] && echo "$(date +%T) built $o" || echo "$(date +%T) FAILED $o"; }
for w in "$@"; do case $w in
core) for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do b $T/obj/$f.o g++ $P -std=c++20 -O2 -w $I -c core/$f.cpp; done;;
engine) b $T/obj/hy41_engine.o g++ $P -std=c++20 -O2 $I -c tools/hy41_engine.cpp; b $T/hy41_engine g++ $T/obj/*.o -lpthread -ldl;;
replay) # the engine's own source on the CPU stand-in: whole load and every launch, no card
  b $T/es.o g++ $P -std=c++20 -O1 $I -DVJ_CPU_STANDIN -c tools/hy41_engine.cpp; b $T/fake.o g++ $P -std=c++20 -O1 -w $I -c ../work/standin/fake_kfd.cpp
  b $T/replay g++ $T/es.o $T/fake.o $(ls $T/obj/*.o | grep -vE 'hy41_engine|kfd_runtime') -lpthread -ldl;;
names) # list of the module folder, and every kernel name of target and draft against the modules (CPU)
  (cd $T/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
  b $T/test_engine g++ $P -std=c++20 -O1 -w $I tests/test_hy41_draft_engine.cpp; b $T/arm_list g++ $P -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp
  $T/test_engine > ../work/draft-engine-test.log || echo "FAIL test_engine"; $T/test_engine q8 >> ../work/draft-engine-test.log || echo "FAIL test_engine q8"; tail -1 ../work/draft-engine-test.log
  { grep KERNEL ../work/draft-engine-test.log | cut -d' ' -f2; for a in 0 1 40 63 64 100 511 512 1200 2000; do $T/arm_list ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines $a; done | awk '/^LAUNCH/{print $3}'; echo vj_hy41_beside_transpose; } | sort -u > $T/names.txt
  python3 -I - $T/mod $T/names.txt $T/cmake/generated/hsaco_gates.inc <<'PY'
import glob, re, sys
have = {k.decode() for f in glob.glob(sys.argv[1] + '/*.hsaco') for k in re.findall(rb'(vj_\w+)\.kd', open(f, 'rb').read())}
want = set(open(sys.argv[2]).read().split()); inc = open(sys.argv[3]).read()
miss = sorted(want - have); gate = sorted(k for k in want if '"' + k + '"' not in inc)
print(('FAIL' if miss or gate else 'PASS'), len(want), 'kernel names; not in a module:', miss, '; not in the gate table:', gate)
PY
  ;;
esac; done
