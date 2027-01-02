#!/bin/bash
# mut_parting.sh : planted faults in tools/iq_chat_parting.hpp and iq_chat_run.hpp; every one must make test_chat_run fail (rc 1, not a build error). Works on a copy.
Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/stack1p; C=$Z/tmp/mutp; export TMPDIR=$Z/tmp; O=$(ls $T/dec3b/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill')
one() { local n=$1 f=$2 a=$3 b=$4 D=$C/$1; mkdir -p $D; for x in core ops planner models include tests; do [ -e $S/$x ] && ln -sfn $S/$x $D/$x; done; cp -r $S/tools $D/tools
  python3 - "$D/tools/$f" "$a" "$b" <<'P' || { echo "$n: text not found"; return; }
import sys; p,a,b=sys.argv[1:]; s=open(p).read(); assert s.count(a)==1,s.count(a); open(p,'w').write(s.replace(a,b))
P
  cd $D; nice taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -w -fno-access-control -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I$S/tests -I/usr/include/libdrm $S/tests/test_chat_run.cpp $O -o $D/run -lpthread -ldl 2>$D/err || { echo "$n: BUILD ERROR $(head -1 $D/err | cut -c1-200)"; return; }
  OMP_NUM_THREADS=1 nice taskset -c 0-8,12-20 $D/run >$D/out 2>&1; local rc=$?; echo "$n rc=$rc $([ $rc = 1 ] && echo CAUGHT || echo MISSED) $(grep -m1 ^FAIL $D/out | cut -c1-90)"; }
P=iq_chat_parting.hpp; R=iq_chat_run.hpp
one limit $P 'kPartingLimit=0.15' 'kPartingLimit=0.5' & one wrongrow $P 'want=n0+uint32_t(x.at)-1u]' 'want=n0+uint32_t(x.at)]' & one keepundone $P 'run(t,n0+s,in,w,0u,out)' 'run(t,n0+s,in,w,1u,out)' &
one gaponly $P 's.below=l[size_t(s.top)]-std::min(' 's.below=l[size_t(s.top)]-std::max(' & one samealways $P 'same=same && ids.size()>x.at' 'same=true; if (false) same=same && ids.size()>x.at' & wait
one alwayson $R 'if (plan.check && !alike' 'if (!alike' & one swapped $R 'w.a=p[n]; w.b=q[n]' 'w.a=q[n]; w.b=p[n]' & one samepath $R '{c,q,y.paths[k]}' '{c,q,x.paths[k]}' & one verdictbywide $P 's.below<=kPartingLimit' '(x.sides.empty()?s.below:0.1)<=kPartingLimit' & one nocheck $P 'program_seconds()+once>end' 'false' & wait
rm -rf $C
