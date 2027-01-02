# pre_clears_cmp.py MERGED RELEASE   clears and copies (vj_hy41_pre_copy) of the merged program (sw- case) against those of the release engine, one text, LAUNCH_RAW of both stand-ins. pre_lists_cmp.py leaves them out: that hid the missing clears of load A.
# 1. Every buffer the release clears before its first prefill launch AND that any prefill launch uses must be cleared as a whole here too, before the first prefill launch. What the release clears and no prefill launch uses is listed with size and order number, not skipped.
# 2. Behind the first launch (inputs of the next batch): same number, order, size, target and distance of the sources.
import struct,sys
LO=(66<<39)+0x1000000000; HI=LO+0x1800000000
def read(p):
    b=open(p,'rb').read(); at=0; out=[]
    while at<len(b):
        h=struct.unpack_from('<9I',b,at); at+=36; n=b[at:at+h[0]].decode(); at+=h[0]; out.append((n,b[at:at+h[1]])); at+=h[1]
    return [x for x in out if x[0].startswith('vj_hy41_pre_') or x[0].startswith('vj_hy41_pq_')]
C='vj_hy41_pre_copy'; words=lambda k:struct.unpack(f'<{len(k)//8}Q',k[:len(k)//8*8])
def split(l):
    f=next(i for i,x in enumerate(l) if x[0]!=C); cl=[]; co=[]
    for i,x in enumerate(l):
        if x[0]==C:
            d,s,n=words(x[1])[:3]; n=(n&0xffffffff)*4
            if i<f and not s: cl.append((d,n))
            elif i>f: co.append((d,s,n))
    return cl,co,[x for x in l if x[0]!=C]
def cmp(A,B):
    ca,wa,la=A; cb,wb,lb=B; use={}; there={}
    if len(la)!=len(lb): return f'{len(la)} against {len(lb)} launches',[],0
    for x,y in zip(la,lb):
        for i,(u,v) in enumerate(zip(words(x[1]),words(y[1]))):
            if LO<=u<HI and LO<=v<HI: there[v]=u; use.setdefault(v,x[0][12:]+' +'+str(i*8))
    unused=[]; n=0; ps=sorted(there)
    for k,(r,size) in enumerate(cb):
        inside=[v for v in ps if r<=v<r+size]
        if not inside: unused.append((k,size)); continue
        for v in inside:
            if (there[v]-(v-r),size) not in ca: return f'NOT CLEARED: buffer {k} of the release, {size} bytes, used by {use[v]}',unused,n
        n+=1
    if len(wa)!=len(wb): return f'{len(wa)} against {len(wb)} copies behind the first launch',unused,n
    for i,(x,y) in enumerate(zip(wa,wb)):
        if x[2]!=y[2] or there.get(y[0])!=x[0] or x[1]-wa[i//8*8][1]!=y[1]-wb[i//8*8][1]: return f'copy {i} differs',unused,n
    return None,unused,n
bad=0
for c in range(3):
    A,B=split(read(f'{sys.argv[1]}.{c}')),split(read(f'{sys.argv[2]}.{c}')); why,unused,n=cmp(A,B)
    seen=0
    if not why:      # every used clear left out once must be seen; a copy to another target too
        seen=sum(cmp((A[0][:i]+A[0][i+1:],A[1],A[2]),B)[0] is not None for i in range(0,len(A[0]),max(1,len(A[0])//12))); w=list(A[1]); w[1]=(w[1][0]+256,)+w[1][1:]; other=cmp((A[0],w,A[2]),B)[0] is not None
        if seen<3 or not other: why='planted errors not seen'
    bad+=bool(why); print(f'card {c}: {len(B[0])} clears of the release before its first launch, {len(A[0])} here; {n} used by the prefill:',why or 'ALL CLEARED HERE TOO',f'| {len(A[1])} copies of inputs','EQUAL' if not why else '',f'| planted: {seen} left-out clears seen')
    print('   cleared by the release, used by no prefill launch (order number: bytes):',', '.join(f'{k}: {s}' for k,s in unused) or 'none')
print('PREFILL CLEARS','DIFFER' if bad else 'EQUAL to the release engine'); sys.exit(bool(bad))
