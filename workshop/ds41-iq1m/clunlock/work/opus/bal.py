# units (decode passes) and token passes per group kind for the fixture routing
rows=[6,3,3,2,2,2,2,2]+[1]*14; load=[0]*6; T=[]
for r in rows:
    used=set()
    t=[]
    for k in range(r):
        b=min((q for q in range(6) if q not in used),key=lambda q:(load[q],q)); used.add(b); load[b]+=1; t.append(b)
    T.append(t)
def cnt(mask,M=2):
    d=p=0
    for t in T:
        n=sum(mask>>q&1 for q in t); d+=-(-n//M); p+=n
    return d,p
print(T)
for M in (1,2,3):
    print(M,'0:',cnt(15,M),'1:',cnt(60,M),'2:',[cnt(48,M),cnt(3,M)],'full',cnt(63,M))
