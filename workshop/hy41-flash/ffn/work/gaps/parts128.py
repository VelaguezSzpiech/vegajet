import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('parts.py').read())
def run(f,N):
    T=collections.defaultdict(lambda:[0]*3); P=set()
    for l in open(f):
        q=l.split(' '); h,t=l.rstrip('\n').split('|',1); w,ka=t.rsplit(' ',1); k=h.split()[-1]
        if w not in Z or int(q[1])>=384: continue
        P.add(q[1]); v=waves(w,k,int(q[5]),int(q[6]),ka); key=(tuple(v),); 
        if key not in memo: memo[key]=makespan([a+b for a,b in v])
        f_=sum(a for a,_ in v)*4/F/240; e=sum(b for _,b in v)*4/F/240
        for i,y in enumerate((f_,e,memo[key]-f_-e)): T[w][i]+=y/3/384
    return T
a=run(W+'lists/bundle.txt',64); b=run(W+'../trace128/lists/rows128all.txt',128)
for w in Z: print('%-18s uneven 64: %5.1f  128: %5.1f | floor+other+uneven 64: %6.1f 128: %6.1f'%(w,a[w][2],b[w][2],sum(a[w]),sum(b[w])))
print('sum uneven %.1f -> %.1f; all three %.1f -> %.1f'%(sum(a[w][2] for w in Z),sum(b[w][2] for w in Z),sum(sum(a[w]) for w in Z),sum(sum(b[w]) for w in Z)))
print('long waves first (order of start changes no sum): uneven us a token, today -> sorted')
for f,n in ((W+'lists/bundle.txt','64'),(W+'../trace128/lists/rows128all.txt','128')):
    T=collections.defaultdict(lambda:[0,0]); mm={}
    for l in open(f):
        q=l.split(' '); h,t=l.rstrip('\n').split('|',1); w,ka=t.rsplit(' ',1); k=h.split()[-1]
        if w not in Z or int(q[1])>=384: continue
        v=tuple(a+b for a,b in waves(w,k,int(q[5]),int(q[6]),ka)); 
        if v not in mm: m0=sum(v)*4/F/240; mm[v]=(makespan(list(v))-m0,makespan(sorted(v,reverse=True))-m0)
        for i in (0,1): T[w][i]+=mm[v][i]/3/384
    print(n,' '.join('%s %.1f->%.1f'%(w,*T[w]) for w in Z),'| sum %.1f -> %.1f'%tuple(sum(T[w][i] for w in Z) for i in (0,1)))
