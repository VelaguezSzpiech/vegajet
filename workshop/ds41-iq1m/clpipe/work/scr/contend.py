import sys,statistics as st
sys.path.insert(0,'.')
from check_trace import read
from collections import defaultdict
new=read(open('fa24.tsv'));old=read(open('../../clprefill/work/joint23.tsv'))
def tab(L,ov):
    D=defaultdict(list)
    for s,q in L.items():
        for r in range(3):
            A=q['A',r]
            for n,a,b in q['P',r]:
                o=sum(max(0,min(b,y)-max(a,x)) for m,x,y in A if m in('copy_few','reduce_few'))
                D[s,r,n].append((b-a,o/(b-a) if b>a else 0))
    return D
N=tab(new,1);O=tab(old,0);R=defaultdict(list)
for k in N:
    if k in O and len(N[k])==len(O[k]):
        for (x,f),(y,_) in zip(N[k],O[k]):
            if y>100:R[k[2],0 if f<.05 else 1 if f<.6 else 2].append((x,y))
print('kernel: us old -> new by share of its time beside the second queue')
for k,v in sorted(R.items()):print('%-18s %-10s n=%3d old %6.0f new %6.0f  x%.2f'%(k[0],('alone','<60%','>=60%')[k[1]],len(v),st.mean(b for a,b in v),st.mean(a for a,b in v),sum(a for a,b in v)/sum(b for a,b in v)))
