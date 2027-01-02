# path.sh: own hand-over count at 1,047,744 for ed3ee580 (own recorder over dec2b's objects), staging set, ship, ship+flagbeside, +flagpeer, both; new places kind by kind
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; A=$Z/audit_dec2; S=$A/src; H=$A/p; W=/srv/dev/projects/ds41-iq1m/clrace3/work; export T H S TMPDIR=$Z/tmp; mkdir -p $H
sed -n '/^p(){/,/^}/p' $W/audit_dec1/homes.sh > $H/p.sh; . $H/p.sh; python3 -I $T/path_rules.py $S/tests/test_iq_long_chain.cpp $S/tests/test_iq_step_list.cpp $H/base.cpp && p $H/base.cpp $H/r.cpp
g++ -std=c++17 -O1 -g -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I$S -I$S/tests -I$S/include -I$S/tools -I/usr/include/libdrm -o $H/r $H/r.cpp $T/dec2b/list/backend.o $T/dec2b/list/rest.a -lpthread -ldl 2>&1 | grep -E " error|undefined"
one(){ f=$H/$2.$3.tsv; env VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 900 setarch -R $H/r $T/dec2b/mod $f $1 $2 $4 >/dev/null 2>$f.err || echo "$1 $2 $3 rc=$? $(tail -1 $f.err | cut -c1-200)"; }
export -f one; P=$((1<<61)); B=$((1<<60))
for m in 1 6; do if [ $m = 1 ]; then l=$((0x2000df597ffa)); s=$((0x7422000df597ffa)); else l=$((0x20005f5b5ffa)); s=$((0x476228125f5b5ffa)); fi
 for v in "live $l" "ship $s" "peer $((s|P))" "beside $((s|B))" "both $((s|P|B))"; do echo "1047744 $m $v"; done; done | xargs -P5 -L1 bash -c 'one "$@"' _
cat > $H/k.py <<'P'
import sys,collections as c
sys.path.insert(0,sys.argv[2]); import path_check as p
H=sys.argv[1]
def kinds(m,v):
    bad,n=p.check(open(f'{H}/{m}.{v}.tsv').read()); k=c.Counter()
    for (q,name,h,rq,rn,size,via),at in bad.items(): k[(q,name,h,rq,rn,size)]+=len(at)
    return k,n
for m in '16':
    K={v:kinds(m,v) for v in ('live','ship','peer','beside','both')}; print('rows',m,{v:(sum(k.values()),n) for v,(k,n) in K.items()})
    new=K['ship'][0]-K['live'][0]; gone=K['live'][0]-K['ship'][0]; print(' new',sum(new.values()),'gone',sum(gone.values()))
    for v in ('peer','beside','both'): print('  new ones closed by',v,sum((new-(new&K[v][0])).values()) )
    for k,n in sorted(new.items(),key=str): print('   ',n,k,'left with beside',min(n,K['beside'][0][k]),'both',min(n,K['both'][0][k]))
    print('  left with both:'); [print('   ',n,k) for k,n in sorted(K['both'][0].items(),key=str)]
P
python3 -B $H/k.py $H $S/tests; rm -rf $H; echo PATHDONE
