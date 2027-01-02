"""parts.py  the eight products: floor | VALU instructions of the program that are no product | uneven filling (makespan of the waves on 240 SIMDs, 3 at a time, each SIMD shared evenly, minus the mean) | rest. Order of start = launch order, next free place. No memory in it."""
import heapq,struct,collections,statistics as st,sys
sys.path.insert(0,'/srv/dev/projects/hy41-flash/ffn/work/trace'); import sheet
W='/srv/dev/projects/hy41-flash/ffn/work/trace/'; sheet.load('/srv/dev-bulk/builds/hy41/ffn/engine_trace2/dump-trace64b/trace.txt',W+'lists/bundle.txt')
F=1725.  # cycles a us
def waves(what,k,gx,gy,ka):
    """[(product instructions, other vector instructions)] in the order of the groups; the last group of a tile adds the pieces up: 2 x (35 VALU x pieces + 105 at the end)"""
    b=bytes.fromhex(ka); o=[]
    if 'diag' in k:
        r=struct.unpack_from('<4I',b,88); ch=struct.unpack_from('<4I',b,136); kd=struct.unpack_from('<4I',b,168); cols,_,g,_,n,_=struct.unpack_from('<6I',b,184)
        for i in range(n):
            K=-(-cols//ch[i])
            for gr in range(g):
                for p in range(K):
                    c=min(ch[i],cols-p*ch[i]); per=89/32 if kd[i] else 14/16
                    o+=[(c*32,c*per+60+(2*(19*K+86) if p==K-1 else 0))]*(r[i]//64)
    else:
        cols,rows,g,_,ch,K=struct.unpack_from('<6I',b,40)
        for gr in range(g):
            for p in range(K):
                c=min(ch,cols-p*ch); o+=[(c*32,c*134/64+60+(4*(34*K+60) if p==K-1 else 0))]*(rows//64)
    assert len(o)==gx*gy,(what,len(o),gx,gy); return o
def makespan(w,S=240,P=3):
    """list scheduling with processor sharing; returns us"""
    # state per SIMD: list of remaining; event simulation
    q=list(reversed(w)); s=[[] for _ in range(S)]; 
    for _ in range(P):
        for i in range(S):
            if q: s[i].append(q.pop())
    ev=[(min(x)*len(x),i,0) for i,x in enumerate(s) if x]; heapq.heapify(ev); last=[0.]*S; ver=[0]*S; end=0
    while ev:
        t,i,v=heapq.heappop(ev)
        if v!=ver[i]: continue
        x=s[i]; d=(t-last[i])/len(x); x=[y-d for y in x if y-d>1e-6]; last[i]=t; end=max(end,t)
        while q and len(x)<P: x.append(q.pop())
        s[i]=x; ver[i]+=1
        if x: heapq.heappush(ev,(t+min(x)*len(x),i,ver[i]))
    return end*4/F
memo={}; Z=['qa+gate+kv_a','router+rd+sh_gu','out','q_b','values','k_b','routed up','shared down']
for a in (0,1536):
    T=collections.defaultdict(lambda:[0]*6)
    for p in range(a,a+384,64):
        base=(sheet.B[0,p][1]+sheet.B[2,p][1])/2; full=sheet.B[1,p][1]; cost=(full-base)/max(len(sheet.L[p,c]) for c in range(3))
        for c in range(3):
            for x in sheet.L[p,c]:
                if x[6] not in Z: continue
                k,w,l,ex,ka=sheet.D[p,c,x[1]]; h=bytes.fromhex(ka); key=(w,ka[176:]) if 'diag' in k else (w,ka[80:])
                if key not in memo:
                    if 'diag' in k: n=sum(struct.unpack_from('<4I',h,88)[i]//64*-(-struct.unpack_from('<I',h,184)[0]//struct.unpack_from('<4I',h,136)[i])*struct.unpack_from('<I',h,192)[0] for i in range(struct.unpack_from('<I',h,200)[0])); g=(n,1)
                    else: q=struct.unpack_from('<6I',h,40); g=(q[1]//64,q[2]*q[5])
                    v=waves(w,k,*g,ka); memo[key]=(sum(a for a,_ in v)*4/F/240,sum(b for _,b in v)*4/F/240,makespan([a+b for a,b in v]),len(v))
                f,e,m,n=memo[key]; t=T[w]; d=x[4]-x[3]-cost
                for i,y in enumerate((d,f,e,m-f-e,d-m,1)): t[i]+=y/(3*384)
    print(f'positions {a}: us a token   time  floor  other instr  uneven  rest | rest us a launch'); S=[0]*5
    for w in Z: t=T[w]; print(f'  {w:18}'+' '.join('%7.1f'%y for y in t[:5])+'   | %6.1f'%(t[4]/t[5])); S=[a+b for a,b in zip(S,t)]
    print('  sum               '+' '.join('%7.1f'%y for y in S[:5]))
print('launch shapes: waves | floor other makespan'); 
for (w,_),v in sorted(memo.items()): print('  %-18s %5d | %6.1f %5.1f %6.1f'%(w,v[3],*v[:3]))
