#!/bin/bash
# rest_dec1.sh : the two remainders of lists_dec1.sh. (1) staging: without the host's own accesses, addresses by order of appearance: equal? (2) draft8: candidate recorder over its -O3 objects (draft8 has only those), host accesses compared
# byte for byte; done counters of a queue counted from the first one in the list, because the candidate sends four uploads less BEFORE the recorded step (flags of the switch flagpeer, off).
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; C=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/dec1; D=$T/dec1b; L=$D/l; export TMPDIR=$T/tmp T C S D L; cd $S
ar rcs $L/o3.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill"); g++ -std=c++17 -O1 -g -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm -o $L/cand3 tests/test_iq_long_chain.cpp $L/o3.a -lpthread -ldl || exit 1
cat > $L/n.py <<'P'
import re,sys
def rd(f,rel):
    t=open(f).read()
    if rel:
        lo={}
        for q,n in re.findall(r'\b(d\d+)n(\d+)\b',t): lo[q]=min(lo.get(q,1<<60),int(n))
        t=re.sub(r'\b(d\d+)n(\d+)\b',lambda m:f'{m[1]}n{int(m[2])-lo[m[1]]}',t)
    return t
a,b=rd(sys.argv[1],1),rd(sys.argv[2],1); print('byte-equal' if a==b else f'{sum(x!=y for x,y in zip(a.splitlines(),b.splitlines()))} lines differ')
P
one(){ local p=$1 m=$2 a=$((1<<49|1<<45|7<<56)) o=$([ $2 = 1 ] && echo 1) live comb k=r$1.$2; live=$([ $o ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))); comb=$([ $o ] && echo $((0x7022000df597ffa|0x8060000000000000)) || echo $((0x70220005f5b5ffa|0xc060081200000000)))
 [ $m = 6 ] && [ $p -lt 262000 ] && comb=$((comb&~(1<<53)))
 g(){ env ${4:+VJ_IQ_DENSE_P8=$4} VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 400 setarch -R $L/$1 $2 $L/$k.$3.$1.tsv $p $m $5 >/dev/null 2>&1; }
 local r="$p $m:"; for x in "none 0" "live $live" "livelong $((live|a))"; do set -- $x; g stag $C/m2/mods $1 "" $2; g cand_s $D/mod $1 "" $2; for w in stag cand_s; do grep -v "^host.access" $L/$k.$1.$w.tsv > $L/$k.$1.$w.h; done; r+=" $1 $(python3 -I $C/listcmp.py $L/$k.$1.stag.h $L/$k.$1.cand_s.h);"; done
 g draft8 $C/draft8/mod comb 3 $comb; g cand3 $D/mod comb 3 $comb; r+=" comb $(python3 -I $L/n.py $L/$k.comb.draft8.tsv $L/$k.comb.cand3.tsv)"; rm -f $L/$k.*; echo "$r"; }
export -f one; for p in 1200 12480 262336 1047744; do for m in 1 2 3 4 5 6; do echo $p $m; done; done | xargs -P5 -L1 bash -c 'one $0 $1' | sort -V; echo RESTDONE
