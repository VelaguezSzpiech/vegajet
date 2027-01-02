#!/usr/bin/env python3
"""Split six-domain IQ1_S survey, rebuild placements with draft memory reserved, compare hits with S302.place."""
import sys, math, json, collections
from pathlib import Path
ROOT=Path('/srv/dev/projects/ds41-iq1m')
sys.path.insert(0,str(ROOT/'main/src/tools'))
from ram_replay import sizes
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('qual6/comb')
DST=Path('qual6/place')
DST.mkdir(parents=True,exist_ok=True)
sz=sizes(str(ROOT/'meta/iq1s_allocation.txt'))
ALL=[(l,e) for l in range(40) for e in range(384)]
# parse segments
seg=[l.split() for l in (OUT/'segments').read_text().splitlines()]
print('segments',seg)
assert [x[0] for x in seg]==['time','text','code','maths','prose','thinking','german','tool-calls'], seg
names=[x[0] for x in seg[2:]]; assert len(names)==6
# load trace rows keyed by (pos,layer)
rows={}
for line in (OUT/'all.trace').open():
    a=list(map(int,line.split())); assert len(a)==8
    pos,l=a[0],a[1]; ids=a[2:]
    assert len(ids)==len(set(ids))==6 and all(0<=e<384 for e in ids)
    rows[(pos,l)]=ids
print('trace rows',len(rows))
# split domains
domains={}; routes_by_domain={}
for name,first,n,*_ in seg:
    first=int(first); n=int(n)
    if name in ('time','text'): continue
    toks=[]; cf=collections.Counter(); ct=collections.Counter()
    for p in range(n):
        token=[]
        for l in range(40):
            ids=rows[(first+p,l)]; token.append(ids)
            if p%2==0:
                for e in ids: cf[l,e]+=1
            else:
                for e in ids: ct[l,e]+=1
        toks.append(token)
    domains[name]=toks
    (dst:=DST/name).mkdir(parents=True,exist_ok=True)
    with (dst/'trace').open('w') as f:
        for p,tok in enumerate(toks):
            for l,ids in enumerate(tok):
                f.write(f'{p} {l} '+' '.join(map(str,ids))+'\n')
    (dst/'counts').write_text(''.join(f'{l} {e} {cf[l,e]+ct[l,e]}\n' for l,e in ALL))
    routes_by_domain[name]=(toks,cf,ct)
all_toks=[(name,domains[name]) for name in names]
fit=collections.Counter(); fit_even=collections.Counter()
for name in names:
    toks,cf,ct=routes_by_domain[name]
    fit.update({k:v for k,v in cf.items()}); fit.update({k:v for k,v in ct.items()}) # wait cf is even, ct odd; combine separately below
fit=collections.Counter(); fit_even=collections.Counter()
for name in names:
    toks,cf,ct=routes_by_domain[name]
    fit.update(cf); fit.update(ct); fit_even.update(cf)
# existing placement files
def load_place(path):
    hot={}
    for line in open(path):
        l,e,b,h=line.split(); hot[(int(l),int(e))]=int(h)
    return hot
S302=load_place(ROOT/'iq1s/work/place/S302.place')
S315=load_place(ROOT/'iq1s/work/place/S315.place')
def hot_bytes(pl): return sum(sz[l] for (l,e),v in pl.items() if v)
cap315=hot_bytes(S315); cap302=hot_bytes(S302)
print('capacity total S315',cap315,'S302',cap302)
def build(counts, cap):
    hot=set(); room=cap
    for k in sorted(ALL,key=lambda k:(-counts[k],k)):
        if sz[k[0]]<=room:
            hot.add(k); room-=sz[k[0]]
    pl={k:int(k in hot) for k in ALL}
    return pl
def save_place(pl,path):
    with open(path,'w') as f:
        for l,e in ALL: f.write(f'{l} {e} {sz[l]} {pl[l,e]}\n')
def report(pl, toks_list, label, domain_name=None):
    # toks_list list of tokens each list of 40 lists ids
    picks=misses=0; copybytes=0; tok=0
    perdom={}
    for name,toks in toks_list:
        tp=tm=tb=tt=0
        for token in toks:
            tt+=1
            for l,ids in enumerate(token):
                for e in ids:
                    tp+=1
                    if not pl[l,e]:
                        tm+=1; tb+=sz[l]
        perdom[name]=(tp,tm,tb,tt)
        picks+=tp; misses+=tm; copybytes+=tb; tok+=tt
    print(f'{label}: experts resident {sum(pl.values())}  outside_cards {100*misses/picks:.2f}%  hit_rate {100*(picks-misses)/picks:.2f}%  copied {copybytes/tok/1e6:.2f} MB/token')
    for name,(tp,tm,tb,tt) in perdom.items():
        print(f'  {name:10s} outside {100*tm/tp:5.1f}%  copied {tb/tt/1e6:6.1f} MB/tok  picks {tp}')
    return dict(resident=int(sum(pl.values())),picks=picks,misses=misses,hit_rate=1-misses/picks,outside=misses/picks,bytes_per_token=copybytes/tok,domains={k:dict(outside=tm/tp,bytes_per_token=tb/tt) for k,(tp,tm,tb,tt) in perdom.items()})
# Build all-domain full counts placements
reserve_per_card=2_400_000_000
reserve_total=3*reserve_per_card
print('draft reserve total bytes',reserve_total,'(2.4 GB/card x3)')
plans={}
enh=[]
for tag,base in [('30.2',cap302),('31.5',cap315)]:
    cap=int(base-reserve_total)
    pl=build(fit,cap); fn=DST/f'S{tag.replace(".","")}_draft.place'; save_place(pl,fn)
    print('built',fn,'capacity',cap,'bytes used',sum(sz[l] for (l,e),v in pl.items() if v)); plans[f'S{tag}_draft']=pl
    # also 2.4 GiB variant at31.5 only
    if tag=='31.5':
        cap2=int(base-3*2.4*2**30); pl2=build(fit,cap2); fn2=DST/'S315_draft240GiB.place'; save_place(pl2,fn2); plans['S315_draft240GiB']=pl2
# held-out even-fit placement at31.5
cap=cap315-reserve_total; pl_ev=build(fit_even,cap); save_place(pl_ev,DST/'S315_draft_even.place'); plans['S315_draft_even']=pl_ev
print('\n=== in-sample (all captured routes) ===')
summary={}
for label,pl in [('S302.place',S302),('S315.place',S315),*plans.items()]:
    summary[label]=report(pl,all_toks,label)
# held-out odd routes only
print('\n=== held-out odd routes (new placements built from even only for _even; full counts also shown) ===')
odd=[(name,[tok for i,tok in enumerate(toks) if i%2]) for name,toks in domains.items()]
for label,pl in [('S302.place',S302),('S315.place',S315),*plans.items()]:
    report(pl,odd,'odd '+label)
json.dump(summary,open(DST/'report.json','w'),indent=2)
