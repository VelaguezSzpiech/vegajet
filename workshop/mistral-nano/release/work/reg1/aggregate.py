import json,sys,statistics as st,collections
f=sys.argv[1]
case=None
arms=collections.defaultdict(list)
for l in open(f):
 if l.startswith('CASE'):case=tuple(map(int,l.split()[1:]))
 if l.startswith('row probe'):case=None
 if case and l.startswith('PART '):
    _,p,m,ms,*other=l.split()
    if p=='D' or p=='V':
        a=arms[case]
        if not a or a[-1]['V']:a.append(collections.Counter())
        a[-1][p]+=float(ms)
        a[-1][p+'w']+=int(m)
        for item in other:
            k,v=item.split('=')
            if 'gemv' in k or k.split('/')[0] in ('direct','ep','merge64','wave64','norm64','pure5'):a[-1][p+'dense']+=float(v)*.001
for case,rows in arms.items():
 n,k=case
 rr=[a for a in rows[1:] if (k in (0,2,8,13) and a['Vw']==n) or (k in (4,5,9,11) and a['Dw']==n and (k in (4,11) or a['Vw']==2*n)) or (k in (7,10) and a['Vw']==3*n)]
 if rr:print(n,k,len(rr),*[round(st.mean(a[y]for a in rr),3) for y in ('Vw','D','V','Vdense')])
