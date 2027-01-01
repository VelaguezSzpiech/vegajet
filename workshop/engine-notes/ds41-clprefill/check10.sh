#!/bin/bash
# build10 + the two planted faults the audit named (rests of the first reading gone; PACED=0 on)
cd /srv/dev-bulk/builds/ds41-iq1m-clprefill; ./build10.sh || exit 1
C=/srv/dev-bulk/builds/ds41-iq1m-clctx; B=$C/dec3b; F=$PWD/draft10/fault; O=$(ls $B/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); export TMPDIR=$PWD/tmp
for n in 1 2; do mkdir -p $F$n; for x in core include ops; do ln -sfn $PWD/st-slots/$x $F$n/$x; done; cp -r st-slots/tools st-slots/tests $F$n/; done
python3 - $F <<'P'
import sys
for n,a,b in ((1,'feed(*target,head,none,err,0u,[&](uint32_t at){ return LongPlace::pace(at,err); })','feed(*target,head,none,err,0u)'),(2,'if (on.empty() || on=="0") return true;','if (on.empty()) return true;')):
    f=f'{sys.argv[1]}{n}/tools/iq_spec_decode.hpp'; s=open(f).read(); assert s.count(a)==1; open(f,'w').write(s.replace(a,b))
P
for n in 1 2; do (cd $F$n; g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$C/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_spec_pass.cpp $O -o t -lpthread -ldl && ./t >log 2>&1; echo "fault $n rc=$?"; grep -m3 -E '^FAIL|ssert' log | cut -c1-200); done; echo CHECKDONE
