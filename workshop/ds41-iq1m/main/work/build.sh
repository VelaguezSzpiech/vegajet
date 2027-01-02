# build.sh DIR: every card program from main/src HEAD into DIR, 8 jobs at low priority
set -euo pipefail
cd /srv/dev/projects/ds41-iq1m/main/work; D=$PWD/$1; S=$PWD/../src; mkdir -p $D/o $D/gen; export TMPDIR=$D
nice -n19 cmake -S $S -B $D/gen -DVEGAJET_CPU_ONLY=ON > $D/cmake.log 2>&1
export D S C="-O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I$S -I$S/include -I/usr/include/libdrm -I$D/gen/generated"
T="ram_t1_decode iq_planes_probe iq_index_probe iq_prefill_decode iq_prefill_index_probe ds41_iq1m_card_verify"
{ grep -h '^core/' t43/srcs; [ -f $D/extra ] && cat $D/extra; for t in $T; do echo tools/$t.cpp; done; } | sort -u |
 xargs -P8 -I{} sh -c 'nice -n19 g++ $C -c $S/{} -o $D/o/$(basename {}).o 2> $D/o/$(basename {}).err || { echo "FAIL {}"; grep -m3 error $D/o/$(basename {}).err; }'
rm -f $D/core.a; ar rcs $D/core.a $(for f in $(grep -h '^core/' t43/srcs); do echo $D/o/$(basename $f).o; done)
for t in $T; do nice -n19 g++ -pthread -Wl,--gc-sections $D/o/$t.cpp.o $D/core.a -o $D/$t 2> $D/$t.link && echo "ok $t" || { echo "LINK $t"; grep -m4 undefined $D/$t.link; }; done
git -C $S rev-parse HEAD > $D/commit; sed "s#work/t43#work/$1#" t43/one.sh > $D/one.sh; cp t43/run.sh $D/
