#!/bin/bash
# masks_test.sh : tests/test_spec_masks.cpp of the slots worktree, with the repair and with the old line in its place (must fail); builds in masks/
set -e; B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; S=$B/slots; O=$B/masks; export TMPDIR=$B/tmp; mkdir -p $O/oldsrc/tools
I="-I$B/gbuild/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"; G="nice g++ -std=c++17 -O1 -fopenmp"
python3 - $S/tools/iq_spec_decode.hpp $O/oldsrc/tools/iq_spec_decode.hpp <<'P'
import sys
s=open(sys.argv[1]).read(); i=s.index('    for (int i=0;i<2;i++) if (const char* v=std::getenv(names[i])'); j=s.index('    if (given) { m[0]|=arm_extra()',i)
open(sys.argv[2],'w').write(s[:i]+'    const char *em1=std::getenv(names[0]),*em6=std::getenv(names[1]);\n    if ((em1 && flowsw::parse(em1,m[0])) || (em6 && flowsw::parse(em6,m[1]))) given=true;\n'+s[j:])
P
cd $S; $G $I -c core/ds41_iq1m_kfd_backend.cpp -o $O/backend.o & $G -fno-access-control $I -c tests/test_spec_masks.cpp -o $O/new.o & (cd $O/oldsrc; $G -fno-access-control -I$O/oldsrc $I -c $S/tests/test_spec_masks.cpp -o $O/old.o) & wait %1; wait %2; wait %3
rm -f $O/rest.a; ar rcs $O/rest.a $(ls $B/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|kfd_backend"); for v in new old; do g++ -fopenmp $O/$v.o $O/backend.o $O/rest.a -lpthread -ldl -o $O/$v; done
export VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1; unset VJ_ALLOW_GPU
for v in new old; do echo "== $v"; rc=0; $O/$v $B/s2/mod > $O/$v.out 2>$O/$v.err || rc=$?; grep -vE "^PASS" $O/$v.out || true; echo "$v: $(grep -c ^PASS $O/$v.out) pass, rc=$rc"; done
