"""draft.py CONTEXT : draft passes of 2 to 6 rows. Trace: targetrows2 (2 to 5 rows, csarows in it), comb2 (six rows). Replay with true dependencies (dag_r3.py of astra2).
'next' = today with p8 dense (dqwhole1 MEASURED per launch), gu_deal, Down through down_toks (SIMULATED + MEASURED gap of the one-row kernel), idxscan with cut selection at 1M (my forecast), csarows at six rows from 262,000.
Then one family changed at a time ON TOP of 'next'. Mix 9/20/12/8/4. All DERIVED."""
import sys,re,csv,io,contextlib,collections,statistics as st
P='/srv/dev/projects/ds41-iq1m/'; ctx=int(sys.argv[1]); far=ctx>200000; R2='/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/'
MIX={2:9,3:20,4:12,5:8,6:4}; BW=842.; FMA=3840*1.725*1e3  # MB/ms=.. bytes per us = 842e3 ; FMA per us = 6.624e6
R={(o,int(m)):float(b)/float(a) for o,m,a,b in re.findall(r'MEASURED (q_b|o_a|o_b) rows=(\d) pairs=\d+ today=([\d.]+) .*? p8=([\d.]+) ',open(P+'clprefill/work/cards/dqwhole1.log',errors='replace').read())}
GU={2:1-229/1300,3:1-376/1763,4:1-532/2202,5:1-724/2566,6:1-487/3071}
TOK={'iq1s':{2:31.0,3:44.3,4:58.2,5:71.4,6:85.0},'iq1m':{2:31.1,3:44.2,4:57.2,5:71.0,6:84.3},'iq2xs':{2:37.9,3:54.4,4:69.6,5:85.8,6:101.6}}; GAP={'iq1s':3.6,'iq1m':2.6,'iq2xs':5.3}
IDX={2:1282,3:1508,4:1764,5:2020,6:2276}; NEXP={1:6,2:10.3,3:14.1,4:17.6,5:20.8,6:23.9}
ex={int(r['layer']):r for r in csv.DictReader(open(P+'mri/mri_experts.csv'))}; src=open(R2+'dag_r3.py').read()
MB={'q_b':1153.4,'o_a':922.7,'o_b':1153.4,'gu_sh':648.8,'dn_sh':324.4,'q8':389.9}; WT={'q_b':1280*32768,'o_a':4096*8192,'o_b':8192*5120,'gu_sh':2*5120*2304,'dn_sh':2304*5120,'q8':5120*1792}
fixed=3.1; tab=collections.defaultdict(dict); own=collections.defaultdict(dict)
for m in MIX:
    t=(P+f'clctx/work/traces/comb2.p{1047920 if far else 1200}.tsv','6','1') if m==6 else (R2+f'traces/targetrows2.p{1047856 if far else 1200}.tsv',str(m),'0')
    sys.argv=['d',*t]; g={'__name__':'x'}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'dag','exec'),g)
    acc=collections.defaultdict(list)
    for x in g['res']:
        N,dep,pure,role,Q,T,first,ht,by=g['build'](x); allq=lambda q,i:True; step=lambda p,keep=allq:g['span'](N,dep,p,Q,first,keep)[0]+ht
        base=step(pure); acc['measured'].append(T); acc['replay'].append(base)
        op={}; last=collections.defaultdict(list)
        for k in N:
            if role.get(k)=='q_b': op[k]='q_b'
            elif role.get(k)=='o_a o_b post' and k.n.startswith('dense_q5k'): last[k.r,k.layer].append(k)
            elif role.get(k)=='shared' and k.n.startswith(('dense_q5k_gu','mixpair')): op[k]='gu_sh'
            elif role.get(k)=='shared' and k.n.startswith('dense_q5k'): op[k]='dn_sh'
            elif k.n.startswith(('dense_q8_0','mixpair_qa')): op[k]='q8'
            elif k.part=='routed' and k.n.startswith('gu_'): op[k]='gu'
            elif k.part=='routed' and k.n.startswith('down_'): op[k]='dn'
        for v in last.values(): v.sort(key=lambda k:k.s); op[v[0]]='o_a'; op[v[-1]]='o_b'
        ngu=collections.Counter((k.r,k.layer,op[k]) for k in op)
        mix6=lambda k:m==6 and k.n.startswith('mixpair') and op.get(k)=='q_b'
        idx=lambda k:any(s in k.n for s in('wave_score','radix','hist','digit','emit','count','cut_','idx_','long_sel','gather')) 
        def nx(k,v):
            o=op.get(k)
            if o in('q_b','o_a','o_b'): return max(v-9,0)*R[o,m]+9 if mix6(k) else v*R[o,m]
            if o=='gu' and k.n.endswith('iq1s'): return v*GU[m]
            if o=='dn':
                for q in TOK:
                    if k.n in(f'down_m6_{q}',f'down_rows_{q}',f'down_rows_f32_{q}'): return min(v,TOK[q][m]+GAP[q])
            if far and m==6 and k.n.startswith('csa_m6'): return v*74.9/145.4
            return v
        p={k:nx(k,v) for k,v in pure.items()}
        if far:
            b0=step(p); lo,hi=0.,1.
            for _ in range(9):
                mid=(lo+hi)/2; d=b0-step({k:v*mid if idx(k) else v for k,v in p.items()})
                lo,hi=(mid,hi) if d>IDX[m] else (lo,mid)
            p={k:v*hi if idx(k) else v for k,v in p.items()}
        nxt=step(p); acc['next'].append(nxt); acc['on its way'].append(base-nxt)
        def lim(k,v):   # matrix at the hard limit: weights read once at 842 GB/s or one FMA per weight and row at the peak, plus 3.1 us per launch
            o=op.get(k)
            if o is None: return v
            if o in WT: by_=MB[o]/40/3*1e6/(BW*1e3) if o!='q8' else MB[o]/40*1e6/(BW*1e3); f=WT[o]*m/(3 if o!='q8' else 1)/FMA
            else:
                e=float(ex[k.layer]['gate_up_MB_a_card' if o=='gu' else 'down_MB_a_card']); by_=e*1e6/(BW*1e3)*NEXP[m]/6; f=6*m*5120*2304*(2 if o=='gu' else 1)/3/FMA; n=ngu[k.r,k.layer,o]; by_/=n; f/=n
            return min(v,max(by_,f)+fixed+(9 if mix6(k) else 0))
        half=lambda k,v:(v+lim(k,v))/2
        fam={'routed gate/up':lambda k:op.get(k)=='gu','routed Down':lambda k:op.get(k)=='dn','routed experts (both)':lambda k:op.get(k) in('gu','dn'),'dense q_b, o_a, o_b (after p8)':lambda k:op.get(k) in('q_b','o_a','o_b'),
             'shared expert':lambda k:op.get(k) in('gu_sh','dn_sh'),'front q_a+KV (Q8)':lambda k:op.get(k)=='q8','ALL matrices':lambda k:k in op}
        for n,sel in fam.items():
            acc[n+' | at the limit'].append(nxt-step({k:lim(k,v) if sel(k) else v for k,v in p.items()})); acc[n+' | half of the gap'].append(nxt-step({k:half(k,v) if sel(k) else v for k,v in p.items()}))
        for q in('q1_0','iq1s','iq1m','iq2xs','iq2xxs'):
            acc[f'gate/up {q} | half of the gap'].append(nxt-step({k:half(k,v) if op.get(k)=='gu' and q+'$' in k.n+'$' else v for k,v in p.items()}))
            acc[f'Down {q} | half of the gap'].append(nxt-step({k:half(k,v) if op.get(k)=='dn' and q+'$' in k.n+'$' else v for k,v in p.items()}))
        csa=lambda k:k.n.startswith('csa_'); glue=lambda k:k.n in('kfd_memcpy_u32','p2p_pub_m6','gtt_pub_m6','p2p_wait_m6'); small=lambda k:k.n.startswith(('state_mix','post_','state_prepare','collapse')) and k.r==0
        for n,sel in {'attention core':csa,'state mix, posts, prepare on card 0':small,'copies, pushes, waits':glue,'state mix alone':lambda k:k.n.startswith('state_mix'),'posts alone':lambda k:k.n.startswith('post_y'),'index work':idx}.items():
            acc[n+' | zero'].append(nxt-step({k:0. if sel(k) else v for k,v in p.items()})); acc[n+' | half'].append(nxt-step({k:v/2 if sel(k) else v for k,v in p.items()}))
        acc['earliest start of every launch'].append(nxt-step(p,lambda q,i:False))
        f1={k:lim(k,v) for k,v in p.items()}; acc['FLOOR 1: all matrices at the limit, rest as next'].append(step(f1))
        f2={k:(v/2 if k not in op else v) for k,v in f1.items()}; acc['FLOOR 2: and every other launch at half'].append(step(f2))
        f3={k:(min(v,fixed) if k not in op else v) for k,v in f1.items()}; acc['FLOOR 3: and every other launch at 3.1 us'].append(step(f3))
        for k,v in p.items(): own[(op.get(k) or ('csa' if csa(k) else 'index' if idx(k) else 'glue' if glue(k) else 'state' if small(k) else 'other')),0 if k.r==0 else 1][m]=own[(op.get(k) or ('csa' if csa(k) else 'index' if idx(k) else 'glue' if glue(k) else 'state' if small(k) else 'other')),0 if k.r==0 else 1].get(m,0)+v/len(g['res'])/(1 if k.r==0 else 2)
    for n,v in acc.items(): tab[n][m]=st.mean(v)
mx=lambda d:sum(MIX[m]*d[m] for m in MIX)/53
print(f'context {ctx}: ms per pass at 2 / 3 / 4 / 5 / 6 rows, then the mix'); w=lambda n,d:print('  '+' '.join(f'{d.get(m,0)/1e3:6.2f}' for m in MIX)+f' | {mx({m:d.get(m,0) for m in MIX})/1e3:6.2f}  {n}')
for n in('measured','replay','on its way','next'): w(n,tab.pop(n))
fl=[n for n in tab if n.startswith('FLOOR')]
for n in fl: w(n,tab.pop(n))
print('savings on top of next, by the mix'); [w(n,d) for n,d in sorted(tab.items(),key=lambda a:-mx(a[1]))]
print('own work in next (card 0 / mean of cards 1, 2)'); [w(f'{n[0]} card {"0" if n[1]==0 else "1,2"}',d) for n,d in sorted(own.items(),key=lambda a:-mx({m:a[1].get(m,0) for m in MIX}))]
