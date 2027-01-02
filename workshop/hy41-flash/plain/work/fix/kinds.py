"""kinds.py   every kind of launch that can be simulated: stamp of trace8 against the simulator at dram 520, with waves, groups, code, and simulated last-wave spread"""
import sys
sys.argv=['x','0','1']; exec(open('/srv/dev-bulk/builds/hy41/plain/xlat/spread.py').read().split("rng=np.random")[0])
import re,statistics as st
T=collections.defaultdict(list)
for s in open('/srv/dev/projects/hy41-flash/draft2/work/cards/trace8.log',errors='replace'):
    if s.startswith('MRI layer='):
        d=dict(re.findall(r'(\w+)=(\S+)',s)); T[re.search(r'part=(.*?) card=',s).group(1),int(d['card']),int(d['layer'])].append(float(d['us']))
mem=[];LL=[]
for s in open(P+'t8.dump'):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    else: LL.append(p)
mem.sort(); SW={'vj_hy41_q8_row1_nb8':'vj_hy41_q8_row1_nb8_t','vj_hy41_lin_qk':'vj_hy41_lin_qk_t'}
def part(p):
    k=p[3][8:]; l=int(p[2]); w=[x for x in ('q_a+kv_a','q_b','attend','values','out','expert_gate','expert_down','ffn_out','engram_kv') ]
    m={'lin_in':'q_a+kv_a','lin_qk':'q_b+k_b+norm','lin_query':'attend+gate','q8s_val':'values','gu_':'expert_gate/up','down_':'expert_down','q8_row1':'ffn_out'}
    for a,b in m.items():
        if k.startswith(a):
            for n in (b,b+'+index_k',b+'+index_store'):
                if ( n,0,l) in T: return n
    if k.startswith('q8s_one') and p[4]=='out' and l>1: return 'out'
G={}
for p in LL:
    w=part(p)
    if w and int(p[2])>1: G.setdefault((p[3],w,p[5]),[]).append(p)
rows=[]
for (k0,w,g),v in G.items():
    k=SW.get(k0,k0); p=v[len(v)//2]; f,q=K.get(k) or find(k); ka=bytes.fromhex(p[8]); segs=[];used=set(); rng=np.random.default_rng(3); ids=np.sort(rng.choice(512,16,replace=False)).astype('<u4'); X=struct.unpack_from('<%dQ'%(len(ka)//8),ka)
    for x in X:
        i=bisect.bisect_right(mem,(x,1<<62))-1
        if i<0 or x>=sum(mem[i]) or i in used: continue
        used.add(i); a,n=mem[i]
        if n>120e6:
            z=struct.unpack_from('<I',ka,48)[0] if '_gu_' in k else n//512
            for e in ids: d=rng.integers(0,256,z,dtype=np.uint8); d[1::2]&=0xBB; segs.append((a+int(e)*z,d))
        else: segs.append((a,np.zeros(n,np.uint8)))
    if 'expert' in w:
        for a,d in segs:
            if a<=X[1]<a+len(d): d[X[1]-a:X[1]-a+64]=ids.view('u1')
    ga,b=int(p[5]),int(p[7]); os.environ['SIM_TL']='/srv/dev-bulk/builds/hy41/plain/fix/tl'
    try: r=card.launch(q,k,ka,(ga*b,1,1),(b,1,1),segs,threads=1,dry=False,par={'dram':520.})
    except Exception as e: print(w,k[8:],str(e)[:120],flush=True); continue
    e={}
    for s in open(f'/srv/dev-bulk/builds/hy41/plain/fix/tl.{ga}'):
        z=s.split(); e.setdefault(int(z[0]),[float(z[2]),0]); e[int(z[0])][1]=float(z[3])
    S=sorted(x[0]/1725 for x in e.values()); E=sorted(x[1]/1725 for x in e.values())
    t=[T[w,0,int(p[2])][0] for p in v if (w,0,int(p[2])) in T]; m=st.mean(t); at=q.kd[k] if isinstance(q.kd,dict) else None
    print(f'{w:22} {k[8:]:18} n {len(t):2d} groups {ga:3d} waves {ga*b//64:4d} | stamp {m:5.2f} sim {r["us"]:5.2f} excess {m-r["us"]:5.2f} (sum {len(t)*(m-r["us"]):4.0f}) | groups start {S[0]:.2f}..{S[-1]:.2f}, end: half {E[len(E)//2]:.2f} 90% {E[int(.9*len(E))]:.2f} last {E[-1]:.2f}',flush=True); rows.append((len(t),m-r['us']))
print('sum of excess, card 0',round(sum(a*b for a,b in rows)),'over',sum(a for a,_ in rows),'launches')
