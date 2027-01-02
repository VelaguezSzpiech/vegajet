"""chain.py  neighbouring launches of the plain step: time today (trace8, MEASURED, less 1.5 us a stamp), weight bytes (launch list), what a join can save (DERIVED)"""
import re,collections,bisect,struct
P='/srv/dev-bulk/builds/hy41/plain/xlat/t8.dump'; T='/srv/dev/projects/hy41-flash/draft2/work/cards/trace8.log'
ST,GAP,RATE=1.5,0.88,890e3   # us a stamp; us between launches; bytes a us
t={}
for s in open(T,errors='replace'):
    m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)',s)
    if m: t[int(m[1]),m[2].split('+index')[0],int(m[3])]=float(m[4])-ST*int(m[5])
mem=collections.defaultdict(list); L=collections.defaultdict(list)
for s in open(P):
    p=s.split()
    if p[0]=='MEM': mem[p[1]].append((int(p[2]),int(p[3])))
    else: L[p[1],int(p[2])].append(p)
for c in mem: mem[c].sort()
def weights(c,ka):
    b=0; used=set(); ka=bytes.fromhex(ka)
    for (x,) in struct.iter_unpack('<Q',ka[:len(ka)//8*8]):
        i=bisect.bisect_right(mem[c],(x,1<<62))-1
        if i>=0 and x<sum(mem[c][i]) and i not in used and mem[c][i][1]>=1_000_000: used.add(i); b+=mem[c][i][1]
    return b
nm=['q_a+kv_a','q_b+k_b+norm','attend+gate','values','out','site_ffn','ffn_in','expert_gate/up','expert_down','ffn_out','site_attn']
kern=['lin_in','lin_qk','lin_query','q8s_val','q8s_one','site4','split_last','gu_s64','down_sl','q8_row1','site4']
eng={1,11,21,31}
def mean(n,ls):
    v=[max(t[l,n,c] for c in range(3)) for l in ls if (l,n,0) in t]; return sum(v)/len(v) if v else 0,len(v)
win=[l for l in range(1,42) if not any(k[0]==l and False for k in t)]
raw=open(T,errors='replace').read(); sp=set(int(x) for x in re.findall(r'layer=(\d+) part=q_a\+kv_a\+index_k card=0',raw))
print('part                 window us  sparse us   n   groups  weights MB window (us at 890 GB/s)')
info={}
for n,k in zip(nm,kern):
    a,na=mean(n,[l for l in range(42) if l not in sp]); b,nb=mean(n,sp)
    g=[x for x in L['1',3] if k in x[3]]; x=g[0] if g else None
    w=weights('1',x[8]) if x else 0
    info[n]=(a,b,na,nb,int(x[5]) if x else 0,w)
    print(f'{n:18} {a:9.1f} {b:9.1f}   {na}+{nb}  {x and x[5]:>5}   {w/1e6:6.2f} ({w/RATE:.1f})')
print('\npair: launches saved | today incl. gap, us a step | gap alone | x0.6')
for i in range(11):
    A,B=nm[i],nm[(i+1)%11]; a,b=info[A],info[B]; n=min(a[2]+a[3],b[2]+b[3])
    tot=a[0]*a[2]+a[1]*a[3]+b[0]*b[2]+b[1]*b[3]+n*GAP
    print(f'{A:15} > {B:15} {n:3} | {tot:6.0f} | {n*GAP:4.0f} | {n*GAP*.6:4.0f} | second: {b[4]} groups, {b[0]:.1f}/{b[1]:.1f} us')
s=sum(max(t[l,p,c] for c in range(3)) for (l,p) in {(k[0],k[1]) for k in t})
print('sum of the parts',round(s))
