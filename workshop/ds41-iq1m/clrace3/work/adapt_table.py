"""adapt_table.py LOG...: per text tok/s of plain, today's drafts, adaptive; equality and near-tie verdicts; totals. Exit 1 if a verdict is not NEAR TIE."""
import re,sys
T={};E={};V=[];G={}
for f in sys.argv[1:]:
    for l in open(f,errors='replace'):
        m=re.search(r'MEASURED SPEC (\S+) (\S+) prompt=\d+ tokens=(\d+) steps=(\d+) raw=(\d+) .*?ms/token=([\d.]+)',l)
        if m: T.setdefault(m[2],{})[m[1]]=(int(m[3]),int(m[3])*float(m[6]),int(m[4]),int(m[5]))
        m=re.search(r'SPEC-EQUAL (\S+) (\S+) equal=(\d+)/\d+ (\S+)',l)
        if m: E[m[2],m[1]]=m[4]=='PASS' and 'same' or 'differs@'+m[3]
        m=re.search(r'MEASURED SPEC-TIE (\S+) (\S+) token (\d+) .*?: (NEAR TIE|JUMP|NOT REPRODUCED) \| (.*)',l)
        if m: V.append(m.groups())
        m=re.search(r'SPEC guard (\S+) (\S+): (.*)',l)
        if m: G[m[2]]=m[3]
arms=[a for a in dict.fromkeys(a for t in T.values() for a in t) if a!='plain']; S={a:[0,0.,0] for a in ['plain']+arms}; below={a:[] for a in arms}
print('%-20s %6s '%('text','plain')+' '.join('%34s'%a[-34:] for a in arms))
for n,t in T.items():
    if len(t)!=len(arms)+1: print(n,'INCOMPLETE'); continue
    r={a:1000*x[0]/x[1] for a,x in t.items()}; row=[]
    for a,x in t.items(): S[a][0]+=x[0]; S[a][1]+=x[1]; S[a][2]+=x[2]
    for a in arms:
        d=100*(r[a]/r['plain']-1); row.append('%34s'%('%.1f (%+.1f%%) %.2f/step %s'%(r[a],d,t[a][0]/t[a][2],E.get((n,a),'?'))))
        if d<0: below[a].append((d,n))
    print('%-20s %6.1f '%(n,r['plain'])+' '.join(row))
for a,x in S.items():
    if x[1]: print('TOTAL %-52s %5.1f tok/s %.2f per step'%(a,1000*x[0]/x[1],x[0]/x[2])+('' if a=='plain' else ' | below plain: %d texts, worst %s'%(len(below[a]),'%.1f%% %s'%min(below[a]) if below[a] else '-')))
for a,n,i,v,t in V: print('%-15s %s %s token %s: %s'%(v,n,a[-20:],i,t))
need=sum(1 for v in E.values() if v!='same'); print('%d differing texts and arms, %d judged, %d near ties'%(need,len(V),sum(v[3]=='NEAR TIE' for v in V)))
sys.exit(need!=sum(v[3]=='NEAR TIE' for v in V))
