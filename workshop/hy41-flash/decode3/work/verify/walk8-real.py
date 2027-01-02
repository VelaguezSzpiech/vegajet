"""walk8-real.py [LAYER]   @walk8 with the REAL weights of one layer: the built modules on the simulator, launches of all three cards at 2, 3, 4 rows. For 16 and 8 rows a sending group:
ffn_first on every card, its cells into the boxes of the peers, then the choice (split_pick2_list) on every card. Every byte that any launch writes is compared, cells in the peers' boxes included. Activations made up."""
import sys; L=int(sys.argv[1]) if len(sys.argv)>1 else 14; sys.argv=['x']; W='/srv/dev-bulk/builds/hy41/decode3/w-early/tools'
sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev/projects/hy41-flash/decode3/work/en2new',W]
from real import *
from hy41_ahead_sim import directory
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/split9/engrt/mod']); print('simulator',card.version(),'layer',L,flush=True)
gg,base,T=directory(); raw=lambda n,a,k,st: np.frombuffer(gg,'u1',k*st,base+T[f'blk.{L}.{n}.weight'][2]+a*st)
def q8(r): r=r.reshape(-1,96,34); return np.concatenate([r[:,:,2:].reshape(len(r),-1),r[:,:,:2].reshape(len(r),-1)],1)
RO=((0,168),(168,168),(336,176)); U=((0,520),(520,520),(1040,496)); act=np.random.default_rng(5).standard_normal((4,3072)).astype('f4'); act[:,::97]*=30; total=0
def weights(c):
    v=raw('ffn_gate_inp',RO[c][0],RO[c][1],12288).view('u4').astype('u8'); r=((v+0x7fff+(v>>16&1))>>16).astype('u2').view('u1')
    g,w=(q8(raw(n,c*512,512,3264)) for n in ('ffn_gate_shexp','ffn_up_shexp')); return r,q8(raw('ffn_routed_down',U[c][0],U[c][1],3264)).ravel(),np.stack([g,w],1).ravel()
WT=[weights(c) for c in range(3)]
def put(m,va,b):
    a,s=m.get(va); assert va-a+b.size<=s.size,'weights behind the buffer'; s[va-a:va-a+b.size]=b
W8={}
def tight(m,b,p):                                              # only what the launches may touch of the weights: any other address there stops the simulator
    need=[(struct.unpack_from('<Q',b,48*i)[0],WT_N(i,b)) for i in range(3)]+[(struct.unpack_from('<Q',p,40)[0],2048)]
    for v,n in need:
        o=m.owner(v)
        if o and o[1]>8<<20: m.all.remove(o)
        m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
    m.all+=[(v&~4095,((v&4095)+n+4095)&~4095) for v,n in need]; m.all=[x for x in m.all if x[1]<=8<<20]; m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
def WT_N(i,b): return struct.unpack_from('<I',b,48*i+24)[0]*(6144 if i==0 else 3264 if i==1 else 6528)
def chain(k,q):
    ms=[Mem(E+f'new-c{c}-k{k}.txt',seed=3) for c in range(3)]; F=[];P=[];rep=[]
    for c,m in enumerate(ms):
        i=next(i for i,r in enumerate(m.runs) if r[1]==L and 'split_first2' in r[2]); F.append(m.runs[i]); P.append(m.runs[i+1]); assert 'split_pick2_list' in P[c][2]
    for c,m in enumerate(ms): tight(m,F[c][7],P[c][7])
    for c,m in enumerate(ms):                                    # boxes of the peers belong to the peer's memory: one array for both
        b=bytearray(F[c][7]); assert struct.unpack_from('<I',b,48+24)[0]==U[c][1] and struct.unpack_from('<I',b,24)[0]==RO[c][1]
        for t in struct.unpack_from('<2Q',b,200):
            p=next((p for p in range(3) if p!=c and ms[p].owner(t)),None); assert p is not None,hex(t)
            a,s=ms[p].get(t); m.all=[x for x in m.all if x[0]!=a]+[(a,s.size)]; m.seg[a]=s; m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
        for i in range(3): put(m,struct.unpack_from('<Q',b,48*i)[0],WT[c][i])
        x=struct.unpack_from('<Q',b,8)[0]
        st=next(v for v in struct.unpack_from('<14I',b,192) if v==12288)
        for r in range(k): put(m,x+r*st,act[r].view('u1'))
        F[c]=(*F[c][:7],b)
    # the receivers' status and counter start at 0, as the engine leaves them
    for c,m in enumerate(ms):
        ka=P[c][7]
        for o in SMALL(ka,m): m.view(o,4)[:]=0
    for c,m in enumerate(ms):
        for v in struct.unpack('<23Q',P[c][7])+struct.unpack('<31Q',F[c][7]): m.get(v) if v>=1<<40 else 0
    before={(c,a):x.copy() for c,m in enumerate(ms) for a,x in m.seg.items()}
    for c,m in enumerate(ms):
        b=F[c][7]
        if q==8:
            n0=RO[c][1]//8; n1=n0+U[c][1]//8
            for i,v in enumerate((n0,n1,240)): struct.pack_into('<I',b,48*i+28,v)
            struct.pack_into('<I',b,32,8); struct.pack_into('<I',b,80,8); struct.pack_into('<2I',b,128,*divmod(512,240-n1))
        else: assert struct.unpack_from('<I',b,32)[0]==16
        r=m.launch(fn,(*F[c][:7],bytes(b))); rep.append(round(r['us'],2))
    for c,m in enumerate(ms): r=m.launch(fn,P[c]); rep.append(round(r['us'],2))
    st=[int(m.view(SMALL(P[c][7],m)[0],4)[0]) for c,m in enumerate(ms)]
    out={}; W8[q,k]=sum(int((x!=before[c,a]).sum()) for c,m in enumerate(ms) for a,x in m.seg.items())
    for c,m in enumerate(ms):
        for a,s in m.seg.items(): out[c,a]=s
    ids=[m.view(struct.unpack_from('<Q',P[c][7],IDS)[0],k*64).copy() for c,m in enumerate(ms)]
    return out,rep,st,ids
IDS=48
def SMALL(ka,m): return [struct.unpack_from('<Q',ka,o)[0] for o in (32,168)]                      # status of the step, counter of the rows
if __name__=='__main__':
    bad=0
    for k in (2,3,4):
        a,ta,sa,ia=chain(k,16); b,tb,sb,ib=chain(k,8); assert a.keys()==b.keys(); n=sum(s.size for s in a.values()); d=sum(int((a[x]!=b[x]).sum()) for x in a); bad+=d+sum(sa)+sum(sb)
        ok=all(len(set(i.view('u4')[r*16:r*16+16]))==16 and i.view('u4').max()<512 for i in ia for r in range(k)); bad+=not ok
        print(f'rows {k}: {n} bytes of memory on three cards, {W8[16,k]} written by the launches with 16 rows, {W8[8,k]} with 8; different: {d}; status {sa} {sb}; 16 legal experts a row {ok}, row 0 card 0 {ia[0].view("u4")[:6]}; us ffn_first and choice, cards 0 1 2: {ta} -> {tb}',flush=True)
    print('PASS' if not bad else 'FAIL')
