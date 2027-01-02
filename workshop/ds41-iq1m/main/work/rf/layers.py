import re,sys,collections
L=open(sys.argv[1],errors='replace').read().split('\n')
flow={}; m1=[]; cur=None
for x in L:
    a=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+) (.*)',x)
    if a:
        l,r,n,p=map(int,a.groups()[:4]); flow[(n,p,r,l)]=a.group(5); continue   # last repetition wins
    a=re.match(r'M1L (\d+) (.*)',x)
    if a:
        l=int(a.group(1))
        if l==0: cur={}; m1.append(cur)
        cur[l]=a.group(2)
def P(s): return {int(i.split(':')[0]):float(i.split(':')[1]) for i in s.split()}
print('one-row forwards:',len(m1))
ref=[d for d in m1 if len(d)==40][-6:]            # the six reference rows are the last complete ones
B=min(k[1] for k in flow)
for n in (1,2,3,4,6):
    for r in range(n):
        out=[];first=None
        for l in range(40):
            k=(n,B,r,l)
            if k not in flow: continue
            a,b=P(flow[k]),P(ref[r][l]); same=set(a)==set(b)
            d=max([abs(a[i]-b[i])/abs(b[i]) for i in a if i in b] or [9])
            if first is None and (not same or d>1e-4): first=l
            out.append(f"{l}:{d:.0e}{'' if same else '!'}")
        print(f'n={n} row={r} first>1e-4 at layer',first,' '.join(out[:24]))
