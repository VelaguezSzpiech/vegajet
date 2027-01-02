#!/usr/bin/env python3
"""sheet.py   Verify pass of 2, 3, 4 rows, per kind of launch and card: number, MB read a launch, floor at 842 GB/s, us today (SIMULATED or from an older trace), gap; old trace beside it.
us today: s = simulator (own runs sim-c*-k*.json, lane astra3 for ffn_first, ffn_out and experts, dram 520); t = trace4 / full1 less 1.6 us a stamp (sites, choice: the simulator needs their contents)."""
import json,re,collections,glob
W=842.; ST=1.6; A='/srv/dev-bulk/builds/hy41/astra3/'; C='/srv/dev/projects/hy41-flash/draft2/work/cards/'
D={1:16,2:27.6,3:37.11,4:45.46}                               # distinct experts a layer: MEASURED at 3 and 4 rows (code), 2 rows between 16 and 37.1
def trace(f,k,e,case='code'):
    v=collections.defaultdict(lambda:[0.,0.,0.,0])
    for l in open(C+f,errors='replace'):
        m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+) rows=(\d) entry=(\d+) case=(\w+)',l)
        if m and (m[6],m[7],m[8])==(str(k),str(e),case):
            q=v[m[2]]; q[int(m[3])]+=float(m[4])-ST*int(m[5]); q[3]+=int(m[5]) if m[3]=='0' else 0
    return v
old={2:trace('full1.log',2,8),3:trace('trace3.log',3,3),4:trace('trace4.log',4,2)}
S={(int(f[5]),int(f[8])):json.load(open(f)) for f in glob.glob('sim-c*-k*.json')}
gu={f:json.load(open(A+f'gbase{f}/gu.json')) for f in (16,18,21,22,23)}; dn=json.load(open(A+'base/us.json'))
walk=json.load(open(A+'wbase/results-17.json'))['cases']; lane=json.load(open(A+'fbase/results-17.json'))['cases']
GU=[(5,207618048,16),(3,308281344,18),(11,346030080,21),(1,283115520,22),(9,257949696,22),(12,427819008,23)]; DN=[(11,173015040,'21'),(7,154140672,'18'),(23,213909504,'23')]
def one(v): return v[0] if isinstance(v,list) else v
def site(k,c):                                             # relay form MEASURED at 4 rows (trace4); 1 row trace8 net 10.7 a site; between them on a line
    v=old[4]; s4=(v['site_ffn'][c]+v['site_attn'][c])/84; s1={0:10.4,1:10.8,2:11.3}[c]; return s1+(s4-s1)*(k-1)/3
def rows(k):
    T=collections.OrderedDict()
    def put(n,cnt,mb,us,src): T[n]=(cnt,mb,us,src)
    s=lambda c,key: next((v for a,v in S.get((c,k),{}).items() if a!='version' and re.match(key,a) and len(v)>1),None)
    def sim(n,key,cnt=None):
        u=[s(c,key) for c in range(3)]
        if not any(u): return
        r=next(x for x in u if x); put(n,cnt or r[0],r[2],[x[1] if x else None for x in u],'s')
    put('expert gate/up',41,sum(n*b for n,b,_ in GU)/41/512*D[k]/1e6,[sum(n*gu[f][k-2] for n,_,f in GU)/41]*3,'s')
    put('expert down',41,sum(n*b for n,b,_ in DN)/41/512*D[k]/1e6,[sum(n*dn[f][k-2] for n,_,f in DN)/41]*3,'s')
    put('sites (relay)',84,3.91*0+0.0,[site(k,c) for c in range(3)],'t')
    sim('out, window','rows_q8s16'); sim('attend+gate, window','rmc_win')
    put('ffn_first (router, shared g/u, routed down)',41,11.50,[walk[f'{c}-{k}'][0] for c in range(3)],'s'); put('ffn_out',41,6.68,[lane[f'{c}-{k}'][0] for c in range(3)],'s')
    sim('q_b+k_b+norm, window',r'rmq_k\d\|[^|]*\|(9|8)'); sim('q_a+kv_a, window',r'rmi_in4_k\d\|q_a\+kv_a\|')
    v=old[k]['ffn_in']; put('choice of the experts + list',41,0,[x/v[3] for x in v[:3]],'t')
    sim('attend+gate+index, sparse','rmk_core|rmc_sp'); sim('values, window',r'rmi_val_k\d\|[^|]*\|8'); sim('q_a+kv_a+index_k, sparse',r'rmi_in4_k\d\|q_a\+kv_a\+'); sim('out, sparse',r'rows_q8s8_k\d\|out'); sim('q_b+k_b+norm, sparse',r'rmq_k\d\|[^|]*\|4'); sim('values, sparse',r'rmi_val_k\d\|[^|]*\|4')
    sim('head screen','rk_screen'); sim('head pick','rk_pick'); sim('dense gate, up','rows_q8s4'); sim('dense down',r'rows_q8s8_k\d\|dense'); sim('argmax','rkt_argmax'); sim('begin','rk_begin'); sim('inputs','rk_copy'); sim('act','rk_act'); sim('engram rows','rkt_engram')
    q=old[k]; e3={2:.55,3:.55,4:.5}[k]                     # engram3 joined kv and site: about half of kv + engram + close is left (MEASURED -113 a round)
    put('engram product + site',8,12.5,[(q['engram_kv'][c]+q['engram'][c]+q['close'][c])*e3/8 for c in range(3)],'t')
    return T
ME={1:7042,2:9497,3:11115,4:12587}; WR={2:617,3:915,4:1226}
if __name__=='__main__':
    for k in (2,3,4):
        T=rows(k); n=0; tot=[0,0,0]; fl=0; print(f'\n== {k} rows. launch | n | MB | floor us | us card 0 / 1 / 2 | gap a launch (worst card) | gap a pass')
        for a,(cnt,mb,us,src) in sorted(T.items(),key=lambda x:-x[1][0]*(max(u or 0 for u in x[1][2])-x[1][1]*1e3/W)):
            u=[x if x is not None else max(y or 0 for y in us) for x in us]; f=mb*1e3/W; n+=cnt; fl+=cnt*f; tot=[t+cnt*x for t,x in zip(tot,u)]
            print(f'{a:44s} {cnt:3d} {mb:6.2f} {f:6.1f}  {u[0]:6.1f} {u[1]:6.1f} {u[2]:6.1f} {src}  {max(u)-f:6.1f} {cnt*(max(u)-f):7.0f}')
        print(f'sum: {n} launches, floor {fl:.0f}, cards {tot[0]:.0f} {tot[1]:.0f} {tot[2]:.0f}, gaps between launches {n*.88:.0f}, together {max(tot)+n*.88:.0f}; MEASURED pass {ME[k]} (climb41 median, code): {ME[k]-max(tot)-n*.88:.0f} not explained')
