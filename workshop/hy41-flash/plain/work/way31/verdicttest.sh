#!/bin/bash
# verdicttest.sh   verdict.py on made-up logs: one good, the rest must be refused
cd "$(dirname "$0")"; T=$(mktemp -d); python3 - $T <<'P'
import sys
T=sys.argv[1]; D=('forwards','backwards'); A=('exact64','rows128','rows128all')
def log(us=(2290,1926,1835), cut=None, sub=None):
    l=[]
    for i,w in enumerate(A):
        for r,d in enumerate(D):
            l.append(f'PASS PART {w} round {r} {d} cards us/tok per 128 positions: '+' '.join([f'{us[i]:.1f}']*15)); l.append(f'ARM {w} round {r}: last logits equal bit by bit, largest difference 0')
    for w in A[1:]: l.append(f'ARM {w} caches of 1920 positions, 42 layers, three cards, 318.5 MB: equal bit by bit')
    l+=['ROWS128 128 rows from 0: plans mixed 18, kept 23, latents 42 and x','ATTEND position 128: x','SMALL 1: x','LATENTS position 128: 30 window and 12 sparse layers in the new kernel, 0 in today\'s','COUNTS 894 launches']
    if cut: l=[x for x in l if cut not in x]
    t='\n'.join(l)+'\n'; return t.replace(*sub) if sub else t
C=dict(good=log(),slow=log((2290,1926,1900)),nologits=log(cut='ARM rows128all round 1'),nocache=log(cut='ARM rows128all caches'),nopass=log(cut='PASS PART rows128all round 1'),noname=log(cut='ATTEND'),differ=log()+'x DIFFER\n',fatal=log()+'FATAL: x\n',oldlat=log(sub=('0 in today','42 in today')))
for k,v in C.items(): open(f'{T}/{k}','w').write(v)
P
bad=0; for f in $T/*; do n=$(basename $f); python3 -B verdict.py $f > $T/o 2>&1; rc=$?; if [ $n = good ]; then [ $rc = 0 ]; else [ $rc != 0 ]; fi || bad=$((bad+1)); echo "$n rc=$rc $(tail -1 $T/o | cut -c1-150)"; done; rm -rf $T; [ $bad = 0 ] && echo "VERDICT TEST PASS" || echo "VERDICT TEST FAIL $bad"
