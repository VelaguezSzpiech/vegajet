"""CPU index model for lexical.hip plus draft_cand_top2. No device API."""
from random import Random
from heapq import nsmallest
rng=Random(127)
sentinel=(float('inf'),0xffffffff)
def wave(scores,g,rows,stride):
    candidates=[]
    for lane in range(64):
        v,v2=sentinel,sentinel
        for b in range(g*256,rows,stride):
            for i in range(4):
                j=b+lane+64*i
                s=(-scores[j],j) if j<rows else sentinel
                if s[0]<v[0]:v2,v=v,s
                elif s[0]<v2[0]:v2=s
        candidates.append((v,v2))
    winner=min(v for v,v2 in candidates)
    runner=min(v2 if v[1]==winner[1] else v for v,v2 in candidates)
    return [winner,runner]
def merge(scores,common,extra,rare):
    rows=common+extra
    slots=[]
    for g in range(88 if rare is not None else 96):
        slots+=wave(scores,g,rows,96*256)
    live=list(range(rows))
    if rare is not None:
        assert len(slots)==176 and len(rare)==64
        for g in range(8):
            group=rare[8*g:8*g+8]
            valid=[j for j in group if common<=j<common+65536]
            live+=valid
            slots+=nsmallest(2,[(-scores[j],j) for j in valid]+[sentinel]*2)
    assert len(slots)==192
    # Reduction order is min by (-score,encoded id) for a tie.
    best=min(slots)
    second=min(x for x in slots if x[1]!=best[1])
    assert [best,second]==nsmallest(2,((-scores[j],j) for j in live))
    assert len(live)==len(set(live))
n=0
for common in (21856,21856,21824):
    size=common+65536
    for mode in range(5):
        if mode==0:s=[0]*size
        if mode==1:s=[rng.randrange(64) for j in range(size)]
        if mode==2:s=[rng.random() for j in range(size)]
        if mode==3:s=[0]*size;s[0]=s[24576]=s[24576*2]=1
        if mode==4:s=list(range(size))
        for extra in (0,10912,32768,65536):
            merge(s,common,extra,None);n+=1
        for k in (0,1,7,9,63,64):
            rare=rng.sample(range(common,size),k)+[0xffffffff]*(64-k)
            if k<63:rare[62:]=[common-1,size]
            rng.shuffle(rare)
            merge(s,common,0,rare);n+=1
print('PASS',n,'rank/case pairs including equal scores, same lane across slabs, last row, partially occupied and stale rare slots')

